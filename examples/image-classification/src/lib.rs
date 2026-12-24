//! Image classification: a picture in, the classes the model reads it into
//! out, each with its probability.
//!
//! Every model that classifies a picture is read the same way, by its meta's
//! `image` (the size the picture is read at, [`compat::look`]) and its
//! `classify`: the classes a logit, and the passes its head takes, in
//! order.
//!
//! ```json
//! {"classify": {"classes": ["tench, Tinca tinca", ...],
//!               "stages": [{"input": "pixels", "output": "logits", "rows": 1}]}}
//! ```
//!
//! A stage names the `reading` it runs under (where the model switches
//! between readings), the `input` it binds — the first stage's is the
//! picture's pixels, each later one's the rows the stage before read — the
//! `output` it reads, and how many rows that is: `1`, one row a lane, or
//! `{"stride": n}`, a row each n-pixel cell of the picture. A stage stating
//! `"pool": "mean"` is handed the mean of those rows instead of all of them
//! (a backbone's global average pool), and reads its one row out.
//!
//! The last stage's output is the logits, a logit a class.

use compat::look::Look;
use inferlet::eta::prelude::*;
use inferlet::model;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The attached picture's name (`pie run --file image=cats.jpg`).
    image: String,
    /// How many classes to answer, likeliest first.
    top: usize,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            image: "image".into(),
            top: 5,
        }
    }
}

#[derive(Serialize)]
struct Class {
    label: String,
    index: usize,
    probability: f32,
}

#[derive(Serialize)]
struct Output {
    /// The size the model read the picture at, its meta's.
    width: u32,
    height: u32,
    classes: Vec<Class>,
}

/// One pass of the model's head, as `classify.stages` states it.
struct Stage {
    reading: Option<String>,
    input: String,
    output: String,
    /// The rows it reads: `Some(n)` for a count, `None` for a row each
    /// `stride` cell of the picture.
    rows: Option<u32>,
    stride: Option<u32>,
    /// Whether what it is handed is averaged to one row first.
    pooled: bool,
}

fn text(v: &Value, key: &str) -> Result<String> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("the model's classify meta states no `{key}`"))
}

fn count(v: &Value, key: &str) -> Result<u32> {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("the model's classify meta states no `{key}` of rows"))
}

/// The model's `classify`: its classes and its stages.
fn stated() -> Result<(Vec<String>, Vec<Stage>)> {
    let meta = inferlet::meta::meta_value()?;
    let classify = meta
        .get("classify")
        .ok_or("the model's meta states no `classify`: it reads no picture into a class")?;
    let classes: Vec<String> = classify
        .get("classes")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    if classes.is_empty() {
        return Err("the model's classify meta names no `classes`".into());
    }
    let stated = classify
        .get("stages")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or("the model's classify meta states no `stages`")?;
    let mut stages = Vec::with_capacity(stated.len());
    for stage in stated {
        let rows = stage
            .get("rows")
            .ok_or("a classify stage states no `rows`")?;
        let (rows, stride) = match rows {
            Value::Object(_) => (None, Some(count(rows, "stride")?)),
            _ => (Some(count(stage, "rows")?), None),
        };
        stages.push(Stage {
            reading: stage
                .get("reading")
                .and_then(Value::as_str)
                .map(str::to_string),
            input: text(stage, "input")?,
            output: text(stage, "output")?,
            rows,
            stride,
            pooled: stage.get("pool").and_then(Value::as_str) == Some("mean"),
        });
    }
    Ok((classes, stages))
}

impl Stage {
    /// Its lane, as the model declares it.
    fn lane(&self) -> Result<model::LaneDecl> {
        match &self.reading {
            Some(reading) => model::lane_of(&[("reading", reading.as_str())]),
            None => model::lane_of(&[]),
        }
    }

    /// The width of the output it reads.
    fn width(&self) -> Result<u32> {
        self.lane()?
            .outputs
            .iter()
            .find(|o| o.name == self.output)
            .map(|o| o.width)
            .ok_or_else(|| format!("the model reads out no `{}`", self.output))
    }

    /// The rows it reads of a picture `height` by `width` pixels.
    fn reads(&self, height: u32, width: u32) -> u32 {
        match (self.rows, self.stride) {
            (Some(rows), _) => rows,
            (None, Some(stride)) => (height / stride) * (width / stride),
            (None, None) => 1,
        }
    }

    /// Its pass over the input `bound`, and the channel its rows land in.
    fn fire(&self, bound: &Channel, rows: u32, pipe: &Pipeline) -> Result<(ForwardPass, Channel)> {
        let pass = ForwardPass::new();
        pass.release_on_drop();
        if let Some(reading) = &self.reading {
            pass.switch(0, "reading", reading)?;
        }
        pass.input(0, &self.input, bound)?;
        if self.pooled {
            pass.readout(&Channel::from([0u32]))?;
        }
        let out = Channel::new([rows, self.width()?], dtype::f32);
        let (name, landing) = (self.output.clone(), out);
        pass.epilogue(move || landing.put(intrinsics::output_rows(0, &name, rows)));
        pass.submit(pipe).map_err(|why| format!("pass: {why}"))?;
        Ok((pass, out))
    }
}

/// `rows` rows of `width` averaged to one, as a backbone's pool averages
/// its cells.
fn mean(rows: &[f32], width: usize) -> Vec<f32> {
    let count = (rows.len() / width).max(1);
    let mut out = vec![0f32; width];
    for row in rows.chunks_exact(width) {
        for (sum, v) in out.iter_mut().zip(row) {
            *sum += v;
        }
    }
    for sum in &mut out {
        *sum /= count as f32;
    }
    out
}

/// The softmax of `logits`.
fn softmax(logits: &[f32]) -> Vec<f32> {
    let most = logits.iter().copied().fold(f32::MIN, f32::max);
    let raised: Vec<f32> = logits.iter().map(|v| (v - most).exp()).collect();
    let total: f32 = raised.iter().sum::<f32>().max(f32::MIN_POSITIVE);
    raised.into_iter().map(|v| v / total).collect()
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let (classes, stages) = stated()?;
    let look = Look::of_meta(&inferlet::meta::meta_value()?)?;
    let blob = inferlet::session::file(&input.image).ok_or_else(|| {
        format!(
            "no file `{}` attached (`--file {}=<path>`)",
            input.image, input.image
        )
    })?;
    let read = look.frames(&blob.bytes())?;
    let (height, width) = (read.height(), read.width());

    // The picture's pixels, seeded host-side: they never enter the guest.
    let pixels = Channel::seeded([height, width, 3], dtype::f32);
    pixels.set_frames(&read)?;

    // Each stage in turn, the one before's rows bound to the next one's
    // input, averaged first where that stage is handed their mean.
    let mut carried = pixels;
    let mut logits = Vec::new();
    for (i, stage) in stages.iter().enumerate() {
        let rows = stage.reads(height, width);
        let pipe = Pipeline::new();
        let (pass, out) = stage.fire(&carried, rows, &pipe)?;
        logits = out.take_host::<Vec<f32>>().await?;
        drop(pass);
        pipe.close();
        if let Some(next) = stages.get(i + 1) {
            let wide = stage.width()? as usize;
            let held = if next.pooled {
                mean(&logits, wide)
            } else {
                logits.clone()
            };
            carried = Channel::from_shaped([(held.len() / wide) as u32, wide as u32], held);
        }
    }

    if logits.len() != classes.len() {
        return Err(format!(
            "the model names {} classes and reads out {} logits",
            classes.len(),
            logits.len()
        ));
    }
    let scores = softmax(&logits);
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let classes = order
        .into_iter()
        .take(input.top.max(1))
        .map(|index| Class {
            label: classes[index].clone(),
            index,
            probability: scores[index],
        })
        .collect();
    Ok(Output {
        width,
        height,
        classes,
    })
}
