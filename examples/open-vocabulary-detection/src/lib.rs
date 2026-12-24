//! Open-vocabulary detection: an image and text queries in, the boxes the
//! model finds for them out, each with its query and score.
//!
//! The model is read by its meta's `detection`: the still it reads (padded
//! square, resized, normalized), a `query` reading (a query's tokens to its
//! embedding at the last row) and a `detect` reading (the still, to each
//! patch's class embedding, logit scale and shift, and box; the class
//! token's row after the patches). A patch's score for a query is the sigmoid of its
//! scaled cosine to the query; its box the model's, `(cx, cy, w, h)` over
//! the padded square.

use inferlet::eta::prelude::*;
use inferlet::frames::{Frames, ImageFormat};
use inferlet::media::Filter;
use inferlet::model;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The attached picture's name (`pie run --file image=cats.jpg`).
    image: String,
    /// The queries, `;`-separated.
    queries: String,
    /// The least score a detection keeps.
    threshold: f32,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            image: "image".into(),
            queries: String::new(),
            threshold: 0.1,
        }
    }
}

#[derive(Serialize)]
struct Detection {
    query: String,
    score: f32,
    /// `[x0, y0, x1, y1]` in the picture's pixels.
    #[serde(rename = "box")]
    bbox: [f32; 4],
}

#[derive(Serialize)]
struct Output {
    width: u32,
    height: u32,
    detections: Vec<Detection>,
}

/// The meta's `detection`, as a guest runs by it.
struct Spec {
    size: u32,
    patch: u32,
    pad: f32,
    mean: [f32; 3],
    std: [f32; 3],
    query: (String, String),
    detect: Value,
}

fn spec() -> Result<Spec> {
    let meta = inferlet::meta::meta_value()?;
    let d = meta
        .get("detection")
        .ok_or("the model's meta states no `detection`: it is no detector")?;
    let s = |v: &Value, k: &str| -> Result<String> {
        v.get(k)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("the model's detection meta states no `{k}`"))
    };
    let n = |k: &str| -> Result<f64> {
        d.get(k)
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("the model's detection meta states no `{k}`"))
    };
    let three = |k: &str| -> Result<[f32; 3]> {
        let v: Vec<f32> = d
            .get(k)
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_f64)
                    .map(|x| x as f32)
                    .collect()
            })
            .unwrap_or_default();
        v.try_into()
            .map_err(|_| format!("the model's detection meta states no three `{k}`"))
    };
    let (query, detect) = (&d["query"], d["detect"].clone());
    Ok(Spec {
        size: n("size")? as u32,
        patch: n("patch_size")? as u32,
        pad: n("pad")? as f32,
        mean: three("mean")?,
        std: three("std")?,
        query: (s(query, "reading")?, s(query, "output")?),
        detect,
    })
}

fn width_of(reading: &str, output: &str) -> Result<u32> {
    let lane = model::lane_of(&[("reading", reading)])?;
    lane.outputs
        .iter()
        .find(|o| o.name == output)
        .map(|o| o.width)
        .ok_or_else(|| format!("the model's `{reading}` reading reads out no `{output}`"))
}

/// One pass: `build` lays it, each `(output, rows, width)` of lane 0 is read back.
async fn fire(
    build: impl FnOnce(&ForwardPass) -> Result<Vec<Channel>>,
    outputs: &[(&str, u32, u32)],
) -> Result<Vec<Vec<f32>>> {
    let pipe = Pipeline::new();
    let pass = ForwardPass::new();
    pass.release_on_drop();
    let keep = build(&pass)?;
    let chans: Vec<Channel> = outputs
        .iter()
        .map(|&(_, rows, width)| Channel::new([rows, width], dtype::f32))
        .collect();
    let specs: Vec<(String, u32)> = outputs
        .iter()
        .map(|&(name, rows, _)| (name.to_string(), rows))
        .collect();
    let put = chans.clone();
    pass.epilogue(move || {
        for ((name, rows), ch) in specs.iter().zip(put.iter()) {
            ch.put(intrinsics::output_rows(0, name, *rows));
        }
    });
    pass.submit(&pipe).map_err(|e| format!("pass: {e}"))?;
    let mut out = Vec::with_capacity(chans.len());
    for ch in chans {
        out.push(ch.take_host::<Vec<f32>>().await?);
    }
    drop(pass);
    pipe.close();
    drop(keep);
    Ok(out)
}

/// A query's embedding: its tokens, wrapped as the model's tokenizer wraps
/// an encoding, read out at the last.
async fn embed(spec: &Spec, text: &str, width: u32) -> Result<Vec<f32>> {
    let (bos, eos) = (
        inferlet::tokenizer::role("bos")?,
        inferlet::tokenizer::role("eos")?,
    );
    let mut tokens = inferlet::tokenizer::only()?.encode(text);
    if tokens.first() != Some(&bos) {
        tokens.insert(0, bos);
    }
    if tokens.last() != Some(&eos) {
        tokens.push(eos);
    }
    let n = tokens.len() as u32;
    let ws = WorkingSet::new();
    ws.reserve(n).map_err(|e| format!("reserve: {e}"))?;
    let positions = Channel::from((0..n).collect::<Vec<u32>>());
    let kv = Channel::from(vec![n]);
    let mut out = fire(
        |pass| {
            pass.switch(0, "reading", &spec.query.0)?;
            let ids = Channel::from(tokens.iter().map(|&t| t as i32).collect::<Vec<i32>>());
            let indptr = Channel::from(vec![0u32, n]);
            pass.embed(&ids, &indptr)?;
            pass.state(
                &[&ws],
                StateGeometry {
                    positions: Some(&positions),
                    slots: Some(&positions),
                    kv_len: Some(&kv),
                    ..StateGeometry::default()
                },
            )?;
            let readout = Channel::from(vec![n - 1]);
            pass.readout(&readout)?;
            Ok(vec![ids, indptr, readout])
        },
        &[(&spec.query.1, 1, width)],
    )
    .await?;
    Ok(out.remove(0))
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let spec = spec()?;
    let queries: Vec<String> = input
        .queries
        .split(';')
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(str::to_string)
        .collect();
    if queries.is_empty() {
        return Err("no query: give `--queries \"a cat;a dog\"`".into());
    }
    let blob = inferlet::session::file(&input.image).ok_or_else(|| {
        format!(
            "no file `{}` attached (`--file {}=<path>`)",
            input.image, input.image
        )
    })?;
    let mut picture = Frames::decode(&blob).map_err(|e| format!("image: {e}"))?;
    if picture.count() > 1 {
        picture = picture.frame(0).map_err(|e| format!("image: {e}"))?;
    }
    let (pw, ph) = (picture.width(), picture.height());

    // The picture padded square at its bottom and right, then resized.
    let side = pw.max(ph);
    let rgb = picture
        .encode(ImageFormat::RawRgb8, None)
        .map_err(|e| format!("image: {e}"))?
        .bytes();
    let pad = (spec.pad * 255.0).round() as u8;
    let mut square = vec![pad; (side * side * 3) as usize];
    for y in 0..ph as usize {
        let row = &rgb[y * pw as usize * 3..][..pw as usize * 3];
        square[y * side as usize * 3..][..pw as usize * 3].copy_from_slice(row);
    }
    let size = spec.size;
    let resized = Frames::from_rgb8(&square, side, side, 1, 0.0)
        .and_then(|f| f.resize(size, size, Filter::Bilinear))
        .and_then(|f| f.encode(ImageFormat::RawRgb8, None))
        .map_err(|e| format!("image: {e}"))?
        .bytes();
    let pixels: Vec<f32> = resized
        .iter()
        .enumerate()
        .map(|(i, &b)| (f32::from(b) / 255.0 - spec.mean[i % 3]) / spec.std[i % 3])
        .collect();

    let field = |k: &str| -> Result<String> {
        spec.detect
            .get(k)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("the model's detection meta states no detect `{k}`"))
    };
    let (detect, detect_in) = (field("reading")?, field("input")?);
    let (classes, scale_shift, boxes) = (
        field("class_embeds")?,
        field("scale_shift")?,
        field("boxes")?,
    );

    let query_w = width_of(&spec.query.0, &spec.query.1)?;
    let mut embedded = Vec::with_capacity(queries.len());
    for q in &queries {
        let e = embed(&spec, q, query_w).await?;
        let norm = e.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        embedded.push(e.iter().map(|v| v / norm).collect::<Vec<f32>>());
    }

    // The detect lane carries the still; its rows are the patches, then
    // the class token's, read out first to last.
    let grid = size / spec.patch;
    let cells = grid * grid;
    let (class_w, box_w) = (width_of(&detect, &classes)?, width_of(&detect, &boxes)?);
    let heads = fire(
        |pass| {
            pass.switch(0, "reading", &detect)?;
            let ch = Channel::from_shaped([size, size, 3], pixels);
            pass.input(0, &detect_in, &ch)?;
            Ok(vec![ch])
        },
        &[
            (&classes, cells, class_w),
            (&scale_shift, cells, 2),
            (&boxes, cells, box_w),
        ],
    )
    .await?;
    let (class_rows, scale_rows, box_rows) = (&heads[0], &heads[1], &heads[2]);

    let span = side as f32;
    let mut detections = Vec::new();
    for at in 0..cells as usize {
        let c = &class_rows[at * class_w as usize..][..class_w as usize];
        let norm = c.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-6;
        let (scale, shift) = (scale_rows[at * 2], scale_rows[at * 2 + 1]);
        let [cx, cy, w, h] = [0, 1, 2, 3].map(|k| box_rows[at * box_w as usize + k]);
        for (q, e) in queries.iter().zip(&embedded) {
            let cos = c.iter().zip(e).map(|(a, b)| a * b).sum::<f32>() / norm;
            let score = sigmoid((cos + shift) * scale);
            if score >= input.threshold {
                detections.push(Detection {
                    query: q.clone(),
                    score,
                    bbox: [
                        ((cx - w / 2.0) * span).clamp(0.0, pw as f32),
                        ((cy - h / 2.0) * span).clamp(0.0, ph as f32),
                        ((cx + w / 2.0) * span).clamp(0.0, pw as f32),
                        ((cy + h / 2.0) * span).clamp(0.0, ph as f32),
                    ],
                });
            }
        }
    }
    detections.sort_by(|a, b| b.score.total_cmp(&a.score));
    Ok(Output {
        width: pw,
        height: ph,
        detections,
    })
}
