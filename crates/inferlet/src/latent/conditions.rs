//! A prompt made into a denoiser's inputs as its model states
//! ([`model::conditions`]): each encoding a text reading's output over the
//! prompt as one of the model's tokenizers spells it, cut or padded to its
//! tokens, every row or the last token's; an input's encodings side by side
//! in blocks, its blocks one after another.

use std::collections::BTreeMap;

use eta_dsl::Tensor;

use super::{PromptTemplate, Trace};
use crate::eta::{
    Channel, ForwardPass, Pipeline, StateGeometry, WorkingSet, broadcast, cast, dtype, gather,
    intrinsics, iota, reshape, scatter_set, transpose,
};
use crate::model::{self, Condition, Encoding, InputAxis, InputDecl, RowCount};
use crate::pieces::Mark;

/// Where an encoding goes in its condition's `[rows, width]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placed {
    pub row: u32,
    pub col: u32,
    pub rows: u32,
    pub width: u32,
}

/// A condition's `(rows, width)`, and where each encoding of each block goes.
type Layout = ((u32, u32), Vec<Vec<Placed>>);

/// A condition's rows and width, and where each encoding of each block goes,
/// `width_of` giving each encoding's output width.
pub(crate) fn layout(
    condition: &Condition,
    mut width_of: impl FnMut(&Encoding) -> Result<u32, String>,
) -> Result<Layout, String> {
    let mut placed = Vec::with_capacity(condition.blocks.len());
    let (mut row, mut widths) = (0, Vec::new());
    for block in &condition.blocks {
        let rows_of = |e: &Encoding| if e.end_row { 1 } else { e.tokens };
        let rows = block.first().map_or(0, rows_of);
        if let Some(other) = block.iter().find(|e| rows_of(e) != rows) {
            return Err(format!(
                "`{}` takes {} rows beside {rows}: encodings side by side are as many rows",
                other.reading,
                rows_of(other)
            ));
        }
        let mut col = 0;
        let mut at = Vec::with_capacity(block.len());
        for encoding in block {
            let width = width_of(encoding)?;
            at.push(Placed {
                row,
                col,
                rows,
                width,
            });
            col += width;
        }
        widths.push(col);
        placed.push(at);
        row += rows;
    }
    let width = match condition.width {
        Some(width) => match widths.iter().find(|&&w| w > width) {
            Some(w) => {
                return Err(format!(
                    "a block is {w} wide and the condition pads to {width}"
                ));
            }
            None => width,
        },
        None => {
            let first = widths.first().copied().unwrap_or(0);
            if let Some(w) = widths.iter().find(|&&w| w != first) {
                return Err(format!(
                    "its blocks are {first} and {w} wide, and it states no width to pad to"
                ));
            }
            first
        }
    };
    Ok(((row, width), placed))
}

/// `ids` cut or padded to `tokens` ids, as a release's pipeline does: a cut
/// keeps the `eos` the ids ended with, padding is `pad`'s. With the index of
/// the last id before padding: the end of text.
pub(crate) fn fitted(
    mut ids: Vec<u32>,
    tokens: u32,
    eos: Option<u32>,
    pad: Option<u32>,
) -> Result<(Vec<u32>, u32), String> {
    let tokens = tokens as usize;
    if ids.len() > tokens {
        let ends = eos.filter(|&eos| ids.last() == Some(&eos));
        ids.truncate(tokens - usize::from(ends.is_some()));
        ids.extend(ends);
    }
    let Some(last) = ids.len().checked_sub(1) else {
        return Err("the prompt spells no token".into());
    };
    if ids.len() < tokens {
        let pad = pad.ok_or("its tokenizer gives no token the role `pad`, to pad a prompt by")?;
        ids.resize(tokens, pad);
    }
    Ok((ids, last as u32))
}

/// One text lane: a prompt as one tokenizer spells it at one length.
struct Lane {
    tokens: Vec<u32>,
    last: u32,
}

/// One encoding written into one prompt's input.
struct Write {
    lane: u32,
    output: String,
    end_row: bool,
    at: Placed,
    input: usize,
}

/// One prompt's input: its channel, its `[rows, width]` as written, and the
/// pass that writes it first (which starts from zeros; each after takes what
/// was written and puts it back with its own).
struct Made {
    channel: Channel,
    shape: (u32, u32),
    first: usize,
}

/// What one pass writes into one prompt's input: its channel, its
/// `[rows, width]`, whether this pass writes it first, and each write with
/// its lane's rows and end of text.
type Written = (Channel, (u32, u32), bool, Vec<(Write, u32, u32)>);

/// Each prompt's inputs `conditions` make, by name: one text pass a reading,
/// each writing its encodings into the inputs they go to. `inputs` are the
/// denoiser's, which each is checked against and shaped by.
pub fn conditioned(
    pipe: &Pipeline,
    conditions: &[Condition],
    inputs: &[&InputDecl],
    template: &PromptTemplate,
    prompts: &[&str],
    trace: &mut Option<Trace>,
) -> Result<Vec<BTreeMap<String, Channel>>, String> {
    if template.drop > 0 {
        return Err("a model stating conditions cuts none of its template's rows".into());
    }
    let mut widths: BTreeMap<(String, String), u32> = BTreeMap::new();
    let width_of = |e: &Encoding| -> Result<u32, String> {
        let lane = model::lane_of(&[("reading", &e.reading)])
            .map_err(|_| format!("this model has no `{}` reading", e.reading))?;
        (lane.outputs.iter().find(|o| o.name == e.output))
            .map(|o| o.width)
            .ok_or_else(|| format!("`{}` reads out no `{}`", e.reading, e.output))
    };
    let mut layouts = Vec::with_capacity(conditions.len());
    for condition in conditions {
        let decl = (inputs.iter().find(|d| d.name == condition.input))
            .ok_or_else(|| format!("the denoiser reads no `{}`", condition.input))?;
        let ((rows, width), placed) = layout(condition, |e| {
            let key = (e.reading.clone(), e.output.clone());
            if let Some(&w) = widths.get(&key) {
                return Ok(w);
            }
            let w = width_of(e)?;
            widths.insert(key, w);
            Ok(w)
        })
        .map_err(|why| format!("`{}`: {why}", condition.input))?;
        if width != decl.width {
            return Err(format!(
                "`{}` is made {width} wide and the denoiser reads it {} wide",
                condition.input, decl.width
            ));
        }
        let rows = match (decl.axis, decl.rows) {
            (InputAxis::Lane, _) if rows == 1 => 1,
            (InputAxis::Lane, _) => {
                return Err(format!(
                    "`{}` is one per lane and is made {rows} rows",
                    condition.input
                ));
            }
            (_, None) => rows,
            (_, Some(RowCount::Exact(n))) if rows <= n => n,
            (_, Some(RowCount::Multiple(n))) => rows.next_multiple_of(n),
            (_, Some(held)) => {
                return Err(format!(
                    "`{}` is made {rows} rows and the denoiser takes {held:?}",
                    condition.input
                ));
            }
        };
        layouts.push((decl.axis, (rows, width), placed));
    }

    // The lanes, a prompt each tokenizer and length, by the reading reading them.
    let mut lanes: Vec<(String, Lane)> = Vec::new();
    let mut lane_of: BTreeMap<(usize, String, String, u32), usize> = BTreeMap::new();
    let mut handles = BTreeMap::new();
    let mut writes: Vec<Vec<Write>> = Vec::new();
    let mut made: Vec<Vec<Made>> = Vec::with_capacity(prompts.len());
    for (p, prompt) in prompts.iter().enumerate() {
        let mut inputs = Vec::with_capacity(conditions.len());
        for (c, (condition, (axis, (rows, width), placed))) in
            conditions.iter().zip(&layouts).enumerate()
        {
            // (filled by the first pass that writes it, taken and put back by each after)
            let channel = match axis {
                InputAxis::Lane => Channel::new([*width], dtype::f32),
                _ => Channel::new([*rows, *width], dtype::f32),
            }
            .queued();
            inputs.push(Made {
                channel,
                shape: (*rows, *width),
                first: usize::MAX,
            });
            for (block, at) in condition.blocks.iter().zip(placed) {
                for (e, &at) in block.iter().zip(at) {
                    let key = (p, e.reading.clone(), e.tokenizer.clone(), e.tokens);
                    let lane = match lane_of.get(&key) {
                        Some(&lane) => lane,
                        None => {
                            if !handles.contains_key(&e.tokenizer) {
                                let handle =
                                    crate::tokenizer::get(&e.tokenizer).ok_or_else(|| {
                                        format!("this model has no tokenizer `{}`", e.tokenizer)
                                    })?;
                                handles.insert(e.tokenizer.clone(), handle);
                            }
                            let tok = &handles[&e.tokenizer];
                            let roles = (tok.role("bos"), tok.role("eos"));
                            let ids = template.tokens(prompt, roles, |run| encode(tok, run));
                            let (tokens, last) = fitted(ids, e.tokens, roles.1, tok.role("pad"))
                                .map_err(|why| format!("`{}`: {why}", e.tokenizer))?;
                            if let Some(trace) = trace {
                                trace.prompts.push(tokens.clone());
                            }
                            lanes.push((e.reading.clone(), Lane { tokens, last }));
                            writes.push(Vec::new());
                            lane_of.insert(key, lanes.len() - 1);
                            lanes.len() - 1
                        }
                    };
                    writes[lane].push(Write {
                        lane: 0,
                        output: e.output.clone(),
                        end_row: e.end_row,
                        at,
                        input: c,
                    });
                }
            }
        }
        made.push(inputs);
    }

    // A pass a reading, in the order the readings are first stated.
    let mut readings: Vec<&str> = Vec::new();
    for (reading, _) in &lanes {
        if !readings.contains(&reading.as_str()) {
            readings.push(reading);
        }
    }
    let prompt_of: Vec<usize> =
        (lane_of.iter()).fold(vec![0; lanes.len()], |mut of, (&(p, ..), &lane)| {
            of[lane] = p;
            of
        });
    for (pass_at, reading) in readings.iter().enumerate() {
        let here: Vec<usize> = (0..lanes.len())
            .filter(|&l| lanes[l].0 == *reading)
            .collect();
        for &l in &here {
            for write in &writes[l] {
                let input = &mut made[prompt_of[l]][write.input];
                input.first = input.first.min(pass_at);
            }
        }
        let decl = model::lane_of(&[("reading", reading)])
            .map_err(|_| format!("this model has no `{reading}` reading"))?;
        let pass = ForwardPass::new();
        let (mut tokens, mut indptr) = (Vec::new(), vec![0u32]);
        for (i, &l) in here.iter().enumerate() {
            pass.switch(i as u32, "reading", reading)?;
            if here.len() > 1 {
                pass.group(i as u32, i as u32)?;
            }
            tokens.extend(lanes[l].1.tokens.iter().map(|&id| id as i32));
            indptr.push(indptr[i] + lanes[l].1.tokens.len() as u32);
        }
        let all = indptr[here.len()];
        pass.embed(&Channel::from(tokens), &Channel::from(indptr.clone()))?;
        pass.readout(&Channel::from_iter(0..all))?;
        if decl.state {
            let sets: Vec<WorkingSet> = here.iter().map(|_| WorkingSet::new()).collect();
            pass.state(&sets.iter().collect::<Vec<_>>(), StateGeometry::default())?;
        }

        // What this pass writes, by the input it goes to.
        let mut into: BTreeMap<(usize, usize), Written> = BTreeMap::new();
        for (i, &l) in here.iter().enumerate() {
            let p = prompt_of[l];
            for write in std::mem::take(&mut writes[l]) {
                let input = &made[p][write.input];
                let entry = into.entry((p, write.input)).or_insert_with(|| {
                    (
                        input.channel,
                        input.shape,
                        input.first == pass_at,
                        Vec::new(),
                    )
                });
                let total = lanes[l].1.tokens.len() as u32;
                entry.3.push((
                    Write {
                        lane: i as u32,
                        ..write
                    },
                    total,
                    lanes[l].1.last,
                ));
            }
        }
        pass.epilogue(move || {
            for (channel, (rows, width), first, writes) in into.values() {
                let mut base = if *first {
                    broadcast(Tensor::constant(0f32), [*rows, *width])
                } else {
                    reshape(channel.take(), [*rows, *width])
                };
                for (write, total, last) in writes {
                    let out = intrinsics::output_rows(write.lane, &write.output, *total);
                    let part = if write.end_row {
                        gather(out, Tensor::constant([*last]))
                    } else {
                        out
                    };
                    base = placed(base, cast(part, dtype::f32), write.at, *width);
                }
                channel.put(reshape(base, channel.shape()));
            }
        });
        pass.submit(pipe)?;
        if let Some(trace) = trace {
            trace.passes.push((*reading).to_string());
        }
    }

    Ok(made
        .into_iter()
        .map(|inputs| {
            (conditions.iter().zip(inputs))
                .map(|(c, made)| (c.input.clone(), made.channel))
                .collect()
        })
        .collect())
}

/// `base` (`[rows, width]`) with `part` written at `at`.
fn placed(base: Tensor, part: Tensor, at: Placed, width: u32) -> Tensor {
    let rows = iota(at.rows) + at.row;
    if at.col == 0 && at.width == width {
        return scatter_set(base, rows, part);
    }
    // Its rows' columns, as rows: the part's columns written over them.
    let strip = transpose(gather(&base, &rows));
    let strip = scatter_set(strip, iota(at.width) + at.col, transpose(part));
    scatter_set(base, rows, transpose(strip))
}

/// `run` as the tokenizer `tok` spells it, its control text marking.
fn encode(tok: &crate::tokenizer::Tokenizer, run: &[(Mark, &str)]) -> Vec<u32> {
    use crate::pie::inferlet::tokenizer as wit;
    let run: Vec<wit::Piece> = (run.iter())
        .map(|&(mark, text)| wit::Piece {
            mark: match mark {
                Mark::Control => wit::Mark::Control,
                Mark::Data => wit::Mark::Data,
            },
            text: text.to_string(),
        })
        .collect();
    tok.encode_marked(&run)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(reading: &str, tokens: u32, end_row: bool) -> Encoding {
        Encoding {
            reading: reading.into(),
            tokenizer: "t".into(),
            output: "hidden".into(),
            tokens,
            end_row,
        }
    }

    #[test]
    fn a_cut_keeps_the_end_and_padding_follows_it() {
        let (eos, pad) = (Some(9), Some(0));
        assert_eq!(
            fitted(vec![1, 2, 9], 5, eos, pad),
            Ok((vec![1, 2, 9, 0, 0], 2))
        );
        assert_eq!(
            fitted(vec![8, 1, 2, 3, 9], 3, eos, pad),
            Ok((vec![8, 1, 9], 2))
        );
        // One that ends in no `eos` is cut where it reaches the length.
        assert_eq!(fitted(vec![1, 2, 3], 2, eos, pad), Ok((vec![1, 2], 1)));
        assert!(fitted(vec![1], 3, eos, None).unwrap_err().contains("`pad`"));
        assert!(fitted(Vec::new(), 3, eos, pad).is_err());
    }

    /// `placed(base, part, at, width)` as the host interpreter runs it.
    fn run_placed(base: &[f32], part: &[f32], at: Placed, width: u32) -> Vec<f32> {
        use eta_compiler::eval::interp::{Instance, NoKernels, PassInputs, Value};
        use eta_dsl::eta::registry::{Axis, EngineCaps, OutputDecl};
        use eta_dsl::eta::validate::bind;
        use eta_dsl::prelude::*;
        let rows = base.len() as u32 / width;
        let leak = |c: Channel| -> &'static Channel { Box::leak(Box::new(c)) };
        let tok = leak(Channel::new([1], dtype::i32));
        let indptr = leak(Channel::from([0u32, 1]));
        let kv_len = leak(Channel::from([1u32]));
        let positions = leak(Channel::from([0u32]));
        let readout = leak(Channel::from([0u32]));
        let out = leak(Channel::new([rows, width], dtype::f32));
        let base_ch = leak(Channel::from(base.to_vec()));
        let part_ch = leak(Channel::from(part.to_vec()));
        tok.put([0i32]);
        let decl = OutputDecl {
            name: "logits".into(),
            axis: Axis::Row,
            width: 1,
            dtype: dtype::f32,
            layers: 0,
            readout: true,
        };
        let mut b = Builder::new(1, 4);
        b.outputs(vec![vec![decl.clone()]]);
        b.bind_port(Port::EmbedTokens, tok);
        b.bind_port(Port::EmbedIndptr, indptr);
        b.bind_port(Port::KvLen, kv_len);
        b.bind_port(Port::Positions, positions);
        b.bind_port(Port::Readout, readout);
        b.stage(Stage::Epilogue, move || {
            tok.put(tok.take());
            positions.put(positions.take());
            let base = reshape(base_ch.read(), [rows, width]);
            let part = reshape(part_ch.read(), [at.rows, at.width]);
            out.put(super::placed(base, part, at, width));
        });
        out.note_host_take();
        let traced = b.build().expect("the epilogue traces");
        let bound = bind(
            traced.container().clone(),
            vec![vec![decl]],
            EngineCaps::default(),
        )
        .expect("the trace binds");
        let order = traced.channel_order();
        let at_ch = |ch: &Channel| order.iter().position(|&gid| gid == ch.gid()).unwrap() as u32;
        let seeds = [
            (at_ch(tok), Value::I32(vec![0])),
            (at_ch(indptr), Value::U32(vec![0, 1])),
            (at_ch(kv_len), Value::U32(vec![1])),
            (at_ch(positions), Value::U32(vec![0])),
            (at_ch(readout), Value::U32(vec![0])),
            (at_ch(base_ch), Value::F32(base.to_vec())),
            (at_ch(part_ch), Value::F32(part.to_vec())),
        ];
        let mut instance = Instance::new(&bound, &seeds).expect("the trace instantiates");
        let inputs = PassInputs {
            outputs: vec![("logits".into(), 0, Value::F32(vec![0.0]))],
        };
        instance
            .step(&bound, &inputs, &mut NoKernels)
            .expect("a step runs");
        let Value::F32(v) = instance.host_take(&bound, at_ch(out)).unwrap() else {
            panic!("f32");
        };
        v
    }

    #[test]
    fn a_part_lands_at_its_rows_and_columns() {
        let base: Vec<f32> = (0..20).map(|i| -(i as f32)).collect();
        let at = |row, col, rows, width| Placed {
            row,
            col,
            rows,
            width,
        };
        // Two rows of three columns, from row 1 and column 1, in a 4x5.
        let got = run_placed(&base, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], at(1, 1, 2, 3), 5);
        let mut want = base.clone();
        for (r, c, v) in [
            (1, 1, 1.0),
            (1, 2, 2.0),
            (1, 3, 3.0),
            (2, 1, 4.0),
            (2, 2, 5.0),
            (2, 3, 6.0),
        ] {
            want[r * 5 + c] = v;
        }
        assert_eq!(got, want);
        // Whole rows.
        let got = run_placed(&base, &[7.0; 10], at(2, 0, 2, 5), 5);
        let mut want = base.clone();
        want[10..].fill(7.0);
        assert_eq!(got, want);
    }

    #[test]
    fn a_prompt_is_cut_and_padded_as_flux1_s_pipeline_does() {
        // CLIP-L's end of text and padding the same id, T5's `</s>` and `<pad>`.
        let goldens: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../drivers/latent/tests/golden/flux1.json"
        ))
        .expect("JSON");
        let ids =
            |v: &serde_json::Value| -> Vec<u32> { serde_json::from_value(v.clone()).expect("ids") };
        for case in goldens["flux1"].as_array().expect("cases") {
            let (clip, end) = fitted(ids(&case["clip"]), 77, Some(49407), Some(49407)).unwrap();
            assert_eq!(clip, ids(&case["clip_77"]), "{}", case["prompt"]);
            assert_eq!(u64::from(end), case["clip_end"].as_u64().unwrap());
            for n in [256, 512] {
                let (t5, _) = fitted(ids(&case["t5"]), n, Some(1), Some(0)).unwrap();
                assert_eq!(t5, ids(&case[format!("t5_{n}")]), "{}", case["prompt"]);
            }
        }
    }

    #[test]
    fn a_prompt_is_cut_and_padded_as_flux1_s_pipeline_hands_its_encoders() {
        // diffusers 0.43.0's FluxPipeline over the CLIP-L and T5 v1.1 tokenizers
        // FLUX.1 ships: the ids each encoder was handed, and CLIP's pooled row.
        let (clip_eos, t5_eos, t5_pad) = (Some(49407), Some(1), Some(0));
        // "A red fox in the snow": padded, CLIP-L by its end of text, T5 by `<pad>`.
        let clip = vec![49406, 320, 736, 3240, 530, 518, 2583, 49407];
        let t5 = vec![71, 1131, 3, 20400, 16, 8, 2983, 1];
        let mut want = clip.clone();
        want.resize(77, 49407);
        assert_eq!(fitted(clip, 77, clip_eos, clip_eos), Ok((want, 7)));
        for n in [256, 512] {
            let mut want = t5.clone();
            want.resize(n as usize, 0);
            assert_eq!(fitted(t5.clone(), n, t5_eos, t5_pad), Ok((want, 7)));
        }
        // 78 CLIP-L ids, cut to 77 keeping the end of text, where it pools.
        let long = vec![
            49406, 320, 736, 3240, 267, 43734, 10749, 530, 2975, 9674, 2583, 16850, 7771, 3144,
            20338, 536, 874, 1395, 267, 902, 9576, 30807, 530, 518, 3153, 1922, 267, 3773, 3360,
            6244, 4348, 18949, 5873, 267, 25276, 840, 539, 3630, 2500, 518, 1203, 3767, 267, 5591,
            7579, 539, 320, 18464, 3833, 1520, 1095, 518, 4682, 267, 320, 8507, 3322, 70, 1254,
            694, 267, 537, 2384, 1520, 320, 14178, 593, 6664, 5448, 633, 902, 26821, 1798, 320,
            7557, 2541, 2390, 49407,
        ];
        let handed = vec![
            49406, 320, 736, 3240, 267, 43734, 10749, 530, 2975, 9674, 2583, 16850, 7771, 3144,
            20338, 536, 874, 1395, 267, 902, 9576, 30807, 530, 518, 3153, 1922, 267, 3773, 3360,
            6244, 4348, 18949, 5873, 267, 25276, 840, 539, 3630, 2500, 518, 1203, 3767, 267, 5591,
            7579, 539, 320, 18464, 3833, 1520, 1095, 518, 4682, 267, 320, 8507, 3322, 70, 1254,
            694, 267, 537, 2384, 1520, 320, 14178, 593, 6664, 5448, 633, 902, 26821, 1798, 320,
            7557, 2541, 49407,
        ];
        assert_eq!(fitted(long, 77, clip_eos, clip_eos), Ok((handed, 76)));
    }

    #[test]
    fn blocks_go_one_after_another_and_encodings_side_by_side() {
        // SD 3.5's context: two CLIPs side by side padded to T5's width, then T5's rows.
        let condition = Condition {
            input: "context".into(),
            blocks: vec![
                vec![enc("text", 77, false), enc("text_2", 77, false)],
                vec![enc("text_3", 256, false)],
            ],
            width: Some(4096),
        };
        let widths = |e: &Encoding| {
            Ok(match e.reading.as_str() {
                "text" => 768,
                "text_2" => 1280,
                _ => 4096,
            })
        };
        let ((rows, width), placed) = layout(&condition, widths).unwrap();
        assert_eq!((rows, width), (333, 4096));
        let at = |row, col, rows, width| Placed {
            row,
            col,
            rows,
            width,
        };
        assert_eq!(placed[0], [at(0, 0, 77, 768), at(0, 768, 77, 1280)]);
        assert_eq!(placed[1], [at(77, 0, 256, 4096)]);

        // A pooled row each side by side, unpadded.
        let pooled = Condition {
            input: "pooled".into(),
            blocks: vec![vec![enc("text", 77, true), enc("text_2", 77, true)]],
            width: None,
        };
        assert_eq!(layout(&pooled, widths).unwrap().0, (1, 2048));

        // Side by side at other row counts, blocks of other widths unpadded,
        // and one wider than its pad are refused.
        let mut bad = pooled.clone();
        bad.blocks[0][1].end_row = false;
        assert!(layout(&bad, widths).unwrap_err().contains("as many rows"));
        let mut bad = condition.clone();
        bad.width = None;
        assert!(layout(&bad, widths).unwrap_err().contains("no width"));
        bad.width = Some(2000);
        assert!(layout(&bad, widths).unwrap_err().contains("pads to 2000"));
    }
}
