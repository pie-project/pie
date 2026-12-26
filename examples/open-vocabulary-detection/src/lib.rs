//! Open-vocabulary detection: an image and what to find in it, text queries
//! or a picture of the thing, in; the boxes the model finds for them out,
//! each with its query and score.
//!
//! The model is read by its meta's `detection`: the still it reads (padded
//! square, resized, normalized), a `query` reading (a query's tokens to its
//! embedding at the last row) and a `detect` reading (the still, to each
//! patch's class embedding, logit scale and shift, and box; the class
//! token's row after the patches). A patch's score for a query is the sigmoid of its
//! scaled cosine to the query; its box the model's, `(cx, cy, w, h)` over
//! the padded square.
//!
//! A picture asks by its thing: its patch of the highest `objectness`, whose
//! class embedding stands where a text's does. Its boxes that overlap a
//! better one are dropped, as the release does for a picture's.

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
    /// The name of an attached picture of a thing to find
    /// (`pie run --file like=cat.jpg -- --like like`).
    like: String,
    /// The least score a detection keeps.
    threshold: f32,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            image: "image".into(),
            queries: String::new(),
            like: String::new(),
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

/// The thing a picture asks by: its box in that picture, and how sure the
/// model is that there is one.
#[derive(Serialize)]
struct Thing {
    #[serde(rename = "box")]
    bbox: [f32; 4],
    objectness: f32,
}

#[derive(Serialize)]
struct Output {
    width: u32,
    height: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    like: Option<Thing>,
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

/// The most a picture's box may overlap a better one of its (intersection
/// over union), as the release's own cut is.
const MOST_OVERLAP: f32 = 0.3;

/// How much `a` and `b` overlap, intersection over union.
fn overlap(a: [f32; 4], b: [f32; 4]) -> f32 {
    let area = |b: [f32; 4]| (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let both = area([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]);
    both / (area(a) + area(b) - both).max(1e-12)
}

/// `v` at length one.
fn unit(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-6;
    v.iter().map(|x| x / norm).collect()
}

/// What the `detect` reading makes of a picture, a row a patch.
struct Seen {
    width: u32,
    height: u32,
    /// The padded square's side in the picture's pixels.
    side: f32,
    class_w: usize,
    classes: Vec<f32>,
    scale_shift: Vec<f32>,
    /// `(cx, cy, w, h)` over the padded square.
    boxes: Vec<f32>,
    /// Empty where it was not asked.
    objectness: Vec<f32>,
}

impl Seen {
    fn class(&self, at: usize) -> &[f32] {
        &self.classes[at * self.class_w..][..self.class_w]
    }

    /// Patch `at`'s box in the picture's pixels, whole.
    fn bbox(&self, at: usize) -> [f32; 4] {
        let [cx, cy, w, h] = [0, 1, 2, 3].map(|k| self.boxes[at * 4 + k] * self.side);
        [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
    }

    /// `bbox` kept inside the picture.
    fn inside(&self, [x0, y0, x1, y1]: [f32; 4]) -> [f32; 4] {
        let (w, h) = (self.width as f32, self.height as f32);
        [
            x0.clamp(0.0, w),
            y0.clamp(0.0, h),
            x1.clamp(0.0, w),
            y1.clamp(0.0, h),
        ]
    }

    /// Each patch's score for the query of unit embedding `query`, where it
    /// is `threshold` at least.
    fn scores(&self, query: &[f32], threshold: f32) -> Vec<(usize, f32)> {
        (0..self.classes.len() / self.class_w)
            .filter_map(|at| {
                let class = unit(self.class(at));
                let cos = class.iter().zip(query).map(|(a, b)| a * b).sum::<f32>();
                let (scale, shift) = (self.scale_shift[at * 2], self.scale_shift[at * 2 + 1]);
                let score = sigmoid((cos + shift) * scale);
                (score >= threshold).then_some((at, score))
            })
            .collect()
    }
}

/// The attached picture `name` read by the `detect` reading, each patch's
/// objectness too where `objects`.
async fn see(spec: &Spec, name: &str, objects: bool) -> Result<Seen> {
    let blob = inferlet::session::file(name)
        .ok_or_else(|| format!("no file `{name}` attached (`--file {name}=<path>`)"))?;
    let mut picture = Frames::decode(&blob).map_err(|e| format!("{name}: {e}"))?;
    if picture.count() > 1 {
        picture = picture.frame(0).map_err(|e| format!("{name}: {e}"))?;
    }
    let (pw, ph) = (picture.width(), picture.height());

    // The picture padded square at its bottom and right, then resized.
    let side = pw.max(ph);
    let rgb = picture
        .encode(ImageFormat::RawRgb8, None)
        .map_err(|e| format!("{name}: {e}"))?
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
        .map_err(|e| format!("{name}: {e}"))?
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
    let object = if objects {
        Some(field("objectness")?)
    } else {
        None
    };

    // The detect lane carries the still; its rows are the patches, then
    // the class token's, read out first to last.
    let grid = size / spec.patch;
    let cells = grid * grid;
    let class_w = width_of(&detect, &classes)?;
    let mut outputs = vec![
        (classes.as_str(), cells, class_w),
        (&scale_shift, cells, 2),
        (&boxes, cells, 4),
    ];
    outputs.extend(object.as_deref().map(|object| (object, cells, 1)));
    let heads = fire(
        |pass| {
            pass.switch(0, "reading", &detect)?;
            let ch = Channel::from_shaped([size, size, 3], pixels);
            pass.input(0, &detect_in, &ch)?;
            Ok(vec![ch])
        },
        &outputs,
    )
    .await?;
    let mut heads = heads.into_iter();
    let mut head = || heads.next().unwrap_or_default();
    Ok(Seen {
        width: pw,
        height: ph,
        side: side as f32,
        class_w: class_w as usize,
        classes: head(),
        scale_shift: head(),
        boxes: head(),
        objectness: head(),
    })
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
    if queries.is_empty() && input.like.is_empty() {
        return Err(
            "nothing to find: give `--queries \"a cat;a dog\"`, or a picture of it by \
                    `--file like=<path>` and `--like like`"
                .into(),
        );
    }
    let mut asked = Vec::with_capacity(queries.len());
    if !queries.is_empty() {
        let width = width_of(&spec.query.0, &spec.query.1)?;
        for q in queries {
            let query = unit(&embed(&spec, &q, width).await?);
            asked.push((q, query));
        }
    }
    let (mut like, mut likeness) = (None, None);
    if !input.like.is_empty() {
        let seen = see(&spec, &input.like, true).await?;
        // The first of equals, as an argmax takes it.
        let (at, objectness) = (seen.objectness.iter().copied().enumerate())
            .reduce(|best, next| if next.1 > best.1 { next } else { best })
            .ok_or("the model saw no patch of the picture to find by")?;
        likeness = Some(unit(seen.class(at)));
        like = Some(Thing {
            bbox: seen.inside(seen.bbox(at)),
            objectness: sigmoid(objectness),
        });
    }

    let seen = see(&spec, &input.image, false).await?;
    let mut detections = Vec::new();
    let mut found = |query: &str, at: usize, score: f32| {
        detections.push(Detection {
            query: query.to_string(),
            score,
            bbox: seen.inside(seen.bbox(at)),
        });
    };
    for (query, embedding) in &asked {
        for (at, score) in seen.scores(embedding, input.threshold) {
            found(query, at, score);
        }
    }
    if let Some(likeness) = &likeness {
        let mut scored = seen.scores(likeness, input.threshold);
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut kept: Vec<[f32; 4]> = Vec::new();
        for (at, score) in scored {
            let bbox = seen.bbox(at);
            if kept
                .iter()
                .all(|&better| overlap(better, bbox) <= MOST_OVERLAP)
            {
                kept.push(bbox);
                found(&input.like, at, score);
            }
        }
    }
    detections.sort_by(|a, b| b.score.total_cmp(&a.score));
    Ok(Output {
        width: seen.width,
        height: seen.height,
        like,
        detections,
    })
}
