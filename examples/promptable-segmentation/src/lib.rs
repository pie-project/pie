//! Promptable segmentation: an image and point or box prompts in, the masks
//! the model draws for them out (PNG, the picture's size) with their
//! predicted IoU. Of a clip, the prompts are on its first frame, and the
//! object is followed through the rest, a mask a frame.
//!
//! The model is read by its readings, as `models/sam2.poem` states them:
//! `vision` (the resized, normalized `pixels` to the frame's `embeddings`
//! and `high_res` skips), `mask.decode` (a group of a `tokens` lane, the
//! output tokens and the prompt rows `[x, y, label]`, and an `image` lane,
//! the embeddings, to the tokens' `mask_heads` and the `image_tokens`) and
//! `mask.upscale` (the image tokens beside the skips to the
//! `mask_features`). A mask's logits are its hypernetwork's weights over
//! the mask features, upsampled bilinearly to the picture. In a clip,
//! `memory.encode` keeps each frame's mask over its `features`, and
//! `memory.attend` reads what is kept into the next frame's in place of its
//! `embeddings`.

use std::cell::RefCell;

use inferlet::eta::prelude::*;
use inferlet::frames::{Clip, Frames, ImageFormat};
use inferlet::lane::{Brings, Lane, Unheld, unheld};
use inferlet::media::Filter;
use serde::{Deserialize, Serialize};

/// The side the model reads every picture at: the release's code resizes
/// each to it (`SAM2Transforms`, its `image_size`), and the model's position
/// table is its grid, so it refuses a picture of any other size.
const SIDE: u32 = 1024;

/// The cells a side of the model's features: 16 pixels each.
const CELLS: usize = SIDE as usize / 16;

/// The frames of a clip decoded together.
const RUN: u32 = 16;
/// The frames a frame of a clip reads the memories of, the prompted one
/// beside them, and the most it reads the object pointers of (the release's
/// `num_maskmem` less one, and its `max_object_pointers_in_encoder`).
const MEMORIES: usize = 6;
const POINTERS: usize = 16;

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The attached picture's name (`pie run --file image=cats.jpg`).
    image: String,
    /// Clicks in the picture's pixels, `x,y;x,y`.
    points: String,
    /// A label a click, `1;0` (1 the object, 0 not it); every click 1 if unstated.
    labels: String,
    /// A box in the picture's pixels, `x0,y0,x1,y1`.
    #[serde(rename = "box")]
    bbox: String,
    /// The three masks of an ambiguous prompt, each with its IoU, instead of
    /// the one the model is surest of.
    multimask: bool,
    /// The normalization the model reads.
    mean: [f32; 3],
    std: [f32; 3],
    /// The written masks' name stem (`<out>_<i>.png`).
    out: String,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            image: "image".into(),
            points: String::new(),
            labels: String::new(),
            bbox: String::new(),
            multimask: false,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            out: "mask".into(),
        }
    }
}

#[derive(Serialize)]
struct Mask {
    file: String,
    /// Over zero where the object is in the frame.
    object_score: f32,
    iou: f32,
    area: u64,
}

#[derive(Serialize)]
struct Output {
    width: u32,
    height: u32,
    masks: Vec<Mask>,
}

fn numbers(text: &str, what: &str) -> Result<Vec<Vec<f32>>> {
    text.split(';')
        .map(str::trim)
        .filter(|g| !g.is_empty())
        .map(|g| {
            g.split(',')
                .map(|v| {
                    v.trim()
                        .parse::<f32>()
                        .map_err(|_| format!("{what}: `{v}` is no number"))
                })
                .collect()
        })
        .collect()
}

fn width_of(reading: &[(&str, &str)], output: &str) -> Result<u32> {
    let lane = model::lane_of(reading)?;
    lane.outputs
        .iter()
        .find(|o| o.name == output)
        .map(|o| o.width)
        .ok_or_else(|| format!("the model's {reading:?} reads out no `{output}`"))
}

/// One pass: `build` lays its lanes, each `(lane, output, rows, width)` is read back.
async fn fire(
    build: impl FnOnce(&ForwardPass) -> Result<Vec<Channel>>,
    outputs: &[(u32, &str, u32, u32)],
) -> Result<Vec<Vec<f32>>> {
    let pipe = Pipeline::new();
    let pass = ForwardPass::new();
    pass.release_on_drop();
    let keep = build(&pass)?;
    let chans: Vec<Channel> = outputs
        .iter()
        .map(|&(_, _, rows, width)| Channel::new([rows, width], dtype::f32))
        .collect();
    let specs: Vec<(u32, String, u32)> = outputs
        .iter()
        .map(|&(lane, name, rows, _)| (lane, name.to_string(), rows))
        .collect();
    let put = chans.clone();
    pass.epilogue(move || {
        for ((lane, name, rows), ch) in specs.iter().zip(put.iter()) {
            ch.put(intrinsics::output_rows(*lane, name, *rows));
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

/// `src` (`n x n`) resampled bilinearly to `w x h`, pixel centers aligned
/// (torch's `interpolate(align_corners=False)`).
fn bilinear(src: &[f32], n: usize, w: usize, h: usize) -> Vec<f32> {
    let axis = |len: usize| -> Vec<(usize, usize, f32)> {
        let scale = n as f32 / len as f32;
        (0..len)
            .map(|i| {
                let x = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
                let x0 = (x.floor() as usize).min(n - 1);
                (x0, (x0 + 1).min(n - 1), x - x0 as f32)
            })
            .collect()
    };
    let (xs, ys) = (axis(w), axis(h));
    let mut out = Vec::with_capacity(w * h);
    for &(y0, y1, fy) in &ys {
        for &(x0, x1, fx) in &xs {
            let top = src[y0 * n + x0] * (1.0 - fx) + src[y0 * n + x1] * fx;
            let bottom = src[y1 * n + x0] * (1.0 - fx) + src[y1 * n + x1] * fx;
            out.push(top * (1.0 - fy) + bottom * fy);
        }
    }
    out
}

/// SAM's stability score: the share of the mask at +delta of the mask at -delta.
fn stability(logits: &[f32], delta: f32) -> f32 {
    let inner = logits.iter().filter(|&&v| v > delta).count();
    let outer = logits.iter().filter(|&&v| v > -delta).count();
    if outer == 0 {
        1.0
    } else {
        inner as f32 / outer as f32
    }
}

/// What `vision` makes of a frame.
struct Seen {
    features: Vec<f32>,
    embeddings: Vec<f32>,
    high_res: Vec<f32>,
}

/// What `mask.decode` and `mask.upscale` make of a frame and its prompts: a
/// mask's logits, IoU and object pointer a mask token.
struct Drawn {
    logits: Vec<Vec<f32>>,
    iou: Vec<f32>,
    pointers: Vec<Vec<f32>>,
    object_score: f32,
}

impl Drawn {
    /// The best of the three masks of an ambiguous prompt.
    fn best(&self) -> usize {
        (1..self.iou.len())
            .reduce(|a, b| if self.iou[b] > self.iou[a] { b } else { a })
            .unwrap_or(0)
    }

    /// The one mask of a prompt, or the best of the three where it is unstable.
    fn surest(&self) -> usize {
        if stability(&self.logits[0], 0.05) >= 0.98 {
            0
        } else {
            self.best()
        }
    }
}

/// What a clip keeps of a frame.
struct Memory {
    cells: Vec<f32>,
    pointer: Vec<f32>,
    absent: bool,
}

/// Whether the frame after `now` others reads the cells of the one `age`
/// before it, and its pointer, of a clip whose frames read `most` pointers
/// back; the prompted frame, the oldest, is always read.
fn reads(now: usize, age: usize, most: usize) -> (bool, bool) {
    (age == now || age <= MEMORIES, age == now || age <= most)
}

/// The most rows of memory a frame of a clip of `count` frames reads beside its
/// own cells, a pointer `quarters` rows; 0 of one frame.
fn widest_recall(count: usize, quarters: usize) -> usize {
    let most = count.min(POINTERS) - 1;
    let rows = |now: usize| {
        let read = (1..=now).map(|age| reads(now, age, most));
        read.map(|(cells, pointer)| {
            usize::from(cells) * CELLS * CELLS + usize::from(pointer) * quarters
        })
        .sum::<usize>()
    };
    (1..count).map(rows).max().unwrap_or(0)
}

/// Refuses a clip of `count` frames one of whose passes the deployment does
/// not hold: `short` says why a frame beside so many rows of memory is not.
fn followed(
    count: usize,
    quarters: usize,
    short: impl Fn(usize) -> Result<Option<Unheld>>,
) -> Result<()> {
    let Some(why) = short(widest_recall(count, quarters))? else {
        return Ok(());
    };
    let mut held = None;
    for n in (2..count).rev() {
        if short(widest_recall(n, quarters))?.is_none() {
            held = Some(n);
            break;
        }
    }
    let instead = match held {
        Some(n) => format!("send a clip of at most {n} frames"),
        None => "send its frames as pictures, one a request".into(),
    };
    Err(format!(
        "following an object through {count} frames, each read beside the memory of those before \
         it, takes {why}: {instead}"
    ))
}

/// The model's readings, and the widths of what they read out.
struct Model {
    features: u32,
    high_res: u32,
    heads: u32,
    mask_features: u32,
    memory: u32,
    mask_tokens: u32,
}

impl Model {
    fn bound() -> Result<Model> {
        let vision = [("reading", "vision")];
        let features = width_of(&vision, "features")?;
        let heads = width_of(
            &[("reading", "mask.decode"), ("stream", "tokens")],
            "mask_heads",
        )?;
        let mask_features = width_of(&[("reading", "mask.upscale")], "mask_features")?;
        // A `mask_heads` row: a hypernetwork and an IoU a mask, the object
        // score and the object pointer (the features' width).
        let mask_tokens = heads.saturating_sub(1 + features) / (mask_features + 1);
        if mask_tokens == 0 || mask_tokens * (mask_features + 1) + 1 + features != heads {
            return Err(format!(
                "mask_heads of {heads} is no hypernetwork and IoU a mask"
            ));
        }
        Ok(Model {
            features,
            high_res: width_of(&vision, "high_res")?,
            heads,
            mask_features,
            memory: width_of(&[("reading", "memory.encode")], "memory")?,
            mask_tokens,
        })
    }

    async fn see(&self, pixels: Vec<f32>) -> Result<Seen> {
        let cells = (CELLS * CELLS) as u32;
        let mut read = fire(
            |pass| {
                pass.switch(0, "reading", "vision")?;
                let ch = Channel::from_shaped([SIDE, SIDE, 3], pixels);
                pass.input(0, "pixels", &ch)?;
                Ok(vec![ch])
            },
            &[
                (0, "features", cells, self.features),
                (0, "embeddings", cells, self.features),
                (0, "high_res", cells, self.high_res),
            ],
        )
        .await?
        .into_iter();
        let mut next = || read.next().unwrap_or_default();
        Ok(Seen {
            features: next(),
            embeddings: next(),
            high_res: next(),
        })
    }

    async fn draw(&self, image: Vec<f32>, high_res: &[f32], prompts: &[[f32; 3]]) -> Result<Drawn> {
        let cells = (CELLS * CELLS) as u32;
        // The output tokens each request leads with: object score, IoU and a
        // token a mask.
        let output_tokens = 2 + self.mask_tokens;
        let rows = output_tokens + prompts.len() as u32;
        let mut table = vec![0f32; (output_tokens * 3) as usize];
        table.extend(prompts.iter().flatten());
        let decoded = fire(
            |pass| {
                for (lane, stream) in [(0, "tokens"), (1, "image")] {
                    pass.switch(lane, "reading", "mask.decode")?;
                    pass.switch(lane, "stream", stream)?;
                    pass.group(lane, 0)?;
                }
                let prompts = Channel::from_shaped([rows, 3], table);
                let image = Channel::from_shaped([cells, self.features], image);
                pass.input(0, "prompts", &prompts)?;
                pass.input(1, "embeddings", &image)?;
                let readout = Channel::from((0..output_tokens).collect::<Vec<u32>>());
                pass.readout(&readout)?;
                Ok(vec![prompts, image, readout])
            },
            &[
                (0, "mask_heads", output_tokens, self.heads),
                (1, "image_tokens", cells, self.features),
            ],
        )
        .await?;
        let (heads, tokens) = (&decoded[0], &decoded[1]);

        let (side, up) = (CELLS as u32, CELLS as u32 * 4);
        let features = fire(
            |pass| {
                pass.switch(0, "reading", "mask.upscale")?;
                let tokens = Channel::from_shaped([side, side, self.features], &tokens[..]);
                let high_res = Channel::from_shaped([side, side, self.high_res], high_res);
                pass.input(0, "image_tokens", &tokens)?;
                pass.input(0, "high_res", &high_res)?;
                Ok(vec![tokens, high_res])
            },
            &[(0, "mask_features", up * up, self.mask_features)],
        )
        .await?
        .remove(0);

        // Each mask token's hypernetwork, then its IoU, the object score and
        // the pointer, as `mask_heads` lays a row.
        let (fw, masks) = (self.mask_features as usize, self.mask_tokens as usize);
        let row = |t: usize| &heads[t * self.heads as usize..][..self.heads as usize];
        let logits = (0..masks)
            .map(|m| {
                let hyper = &row(2 + m)[m * fw..][..fw];
                features
                    .chunks_exact(fw)
                    .map(|f| f.iter().zip(hyper).map(|(a, b)| a * b).sum())
                    .collect()
            })
            .collect();
        Ok(Drawn {
            logits,
            iou: row(1)[masks * fw..][..masks].to_vec(),
            pointers: (0..masks)
                .map(|m| row(2 + m)[masks * (fw + 1) + 1..].to_vec())
                .collect(),
            object_score: row(0)[masks * (fw + 1)],
        })
    }

    /// The memory of a frame's mask: `mask`, a value from 0 to 1 a pixel.
    async fn remember(
        &self,
        features: &[f32],
        mask: impl Fn(f32) -> f32,
        logits: &[f32],
    ) -> Result<Vec<f32>> {
        let side = SIDE as usize;
        let full = bilinear(logits, CELLS * 4, side, side);
        let mut cells = Vec::with_capacity(side * side);
        for cell in 0..CELLS * CELLS {
            let (top, left) = (cell / CELLS * 16, cell % CELLS * 16);
            for y in top..top + 16 {
                let row = &full[y * side + left..][..16];
                cells.extend(row.iter().map(|&v| mask(v) * 20.0 - 10.0));
            }
        }
        let side = CELLS as u32;
        let mut read = fire(
            |pass| {
                pass.switch(0, "reading", "memory.encode")?;
                let mask = Channel::from_shaped([side, side, 256], cells);
                let features = Channel::from_shaped([side, side, self.features], features);
                pass.input(0, "mask", &mask)?;
                pass.input(0, "features", &features)?;
                Ok(vec![mask, features])
            },
            &[(0, "memory", side * side, self.memory)],
        )
        .await?;
        Ok(read.remove(0))
    }

    /// The features of the frame after those of `kept`, its first the
    /// prompted one, the clip `count` frames long.
    async fn recall(&self, features: Vec<f32>, kept: &[Memory], count: usize) -> Result<Vec<f32>> {
        let now = kept.len();
        let (mut rows, mut at) = (Vec::new(), Vec::new());
        for (i, m) in kept.iter().enumerate() {
            let (age, absent) = (now - i, f32::from(u8::from(m.absent)));
            let most = count.min(POINTERS) - 1;
            let (cells, pointer) = reads(now, age, most);
            if cells {
                rows.extend_from_slice(&m.cells);
                let age = if i == 0 { 0.0 } else { age as f32 };
                at.extend((0..CELLS * CELLS).flat_map(|cell| [age, cell as f32, absent]));
            }
            if pointer {
                rows.extend_from_slice(&m.pointer);
                let age = age as f32 / most as f32;
                let quarters = m.pointer.len() / self.memory as usize;
                at.extend((0..quarters).flat_map(|q| [age, -1.0 - q as f32, absent]));
            }
        }
        let cells = (CELLS * CELLS) as u32;
        let mut read = fire(
            |pass| {
                for (lane, stream) in [(0, "image"), (1, "memory")] {
                    pass.switch(lane, "reading", "memory.attend")?;
                    pass.switch(lane, "stream", stream)?;
                    pass.group(lane, 0)?;
                }
                let n = at.len() as u32 / 3;
                let features = Channel::from_shaped([cells, self.features], features);
                let memory = Channel::from_shaped([n, self.memory], rows);
                let at = Channel::from_shaped([n, 3], at);
                pass.input(0, "features", &features)?;
                pass.input(1, "memory", &memory)?;
                pass.input(1, "memory_at", &at)?;
                // The frame's rows alone are read out.
                let readout = Channel::from((0..cells).collect::<Vec<u32>>());
                pass.readout(&readout)?;
                Ok(vec![features, memory, at, readout])
            },
            &[(0, "memory_features", cells, self.features)],
        )
        .await?;
        Ok(read.remove(0))
    }
}

/// Sends the mask of `logits` (a value a pixel, `w x h`) as `file`.
fn send(logits: &[f32], w: u32, h: u32, file: String, iou: f32, object_score: f32) -> Result<Mask> {
    let rgb: Vec<u8> = logits
        .iter()
        .flat_map(|&v| [if v > 0.0 { 255u8 } else { 0 }; 3])
        .collect();
    let png = Frames::from_rgb8(&rgb, w, h, 1, 0.0)
        .and_then(|f| f.encode(ImageFormat::Png, None))
        .map_err(|e| format!("mask: {e}"))?;
    inferlet::session::send_file(&png, Some(&file));
    Ok(Mask {
        file,
        object_score,
        iou,
        area: logits.iter().filter(|&&v| v > 0.0).count() as u64,
    })
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let blob = inferlet::session::file(&input.image).ok_or_else(|| {
        format!(
            "no file `{}` attached (`--file {}=<path>`)",
            input.image, input.image
        )
    })?;
    let clip = Clip::open(&blob).map_err(|e| format!("image: {e}"))?;
    let (pw, ph, count) = (clip.width(), clip.height(), clip.count());
    if count > 1 && input.multimask {
        return Err("an object is followed through a clip by one mask, not `--multimask`".into());
    }
    let size = SIDE;
    // A run of the clip's frames is decoded at a time, and one run held.
    let held: RefCell<Option<(u32, Frames)>> = RefCell::new(None);
    let frame = |i: u32| {
        let (run, at) = (i / RUN, i % RUN);
        let mut held = held.borrow_mut();
        if held.as_ref().is_none_or(|(of, _)| *of != run) {
            let run_of: Vec<u32> = (run * RUN..count.min((run + 1) * RUN)).collect();
            *held = Some((run, clip.frames(&run_of, size, size, Filter::Bilinear)?));
        }
        held.as_ref()
            .map_or(Err("no frame".into()), |(_, frames)| frames.frame(at))
    };
    let pixels = |i: u32| -> Result<Vec<f32>> {
        let rgb = frame(i)
            .and_then(|f| f.encode(ImageFormat::RawRgb8, None))
            .map_err(|e| format!("image: {e}"))?
            .bytes();
        Ok(rgb
            .iter()
            .enumerate()
            .map(|(i, &b)| (f32::from(b) / 255.0 - input.mean[i % 3]) / input.std[i % 3])
            .collect())
    };

    // The prompt rows, in the model's pixels: the clicks, then a box's
    // corners and a padding point, or after clicks alone a padding point.
    let (sx, sy) = (size as f32 / pw as f32, size as f32 / ph as f32);
    let points = numbers(&input.points, "points")?;
    let labels: Vec<f32> = if input.labels.trim().is_empty() {
        vec![1.0; points.len()]
    } else {
        numbers(&input.labels, "labels")?
            .into_iter()
            .flatten()
            .collect()
    };
    if labels.len() != points.len() {
        return Err(format!(
            "{} labels for {} points",
            labels.len(),
            points.len()
        ));
    }
    let mut prompts: Vec<[f32; 3]> = Vec::new();
    for (p, &l) in points.iter().zip(&labels) {
        let [x, y] = p[..] else {
            return Err(format!("a point is `x,y`, not {p:?}"));
        };
        prompts.push([x * sx, y * sy, l]);
    }
    let boxes = numbers(&input.bbox, "box")?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    match boxes[..] {
        [] => prompts.push([0.0, 0.0, -1.0]),
        [x0, y0, x1, y1] => {
            prompts.push([x0 * sx, y0 * sy, 2.0]);
            prompts.push([x1 * sx, y1 * sy, 3.0]);
            prompts.push([0.0, 0.0, -1.0]);
        }
        _ => return Err("a box is `x0,y0,x1,y1`".into()),
    }
    if prompts.len() == 1 {
        return Err("no prompt: give `--points` or `--box`".into());
    }

    let model = Model::bound()?;
    // (asked before the first frame, not found at the third)
    let quarters = (model.features / model.memory.max(1)) as usize;
    let [image, memory] = ["image", "memory"].map(|on| Lane::on("memory.attend", Some(on)));
    let (image, memory) = (image?, memory?);
    let brings = |lane, rows: usize| Brings {
        lane,
        rows: rows as u32,
        voxels: 0,
    };
    followed(count as usize, quarters, |kept| match kept {
        0 => Ok(None),
        kept => unheld(&[brings(&image, CELLS * CELLS), brings(&memory, kept)]),
    })?;
    let seen = model.see(pixels(0)?).await?;
    let drawn = model
        .draw(seen.embeddings, &seen.high_res, &prompts)
        .await?;
    let mut masks = Vec::new();
    if count == 1 {
        let picked = if input.multimask {
            (1..drawn.iou.len()).collect()
        } else {
            vec![drawn.surest()]
        };
        for (i, &m) in picked.iter().enumerate() {
            let n = size as usize;
            let full = bilinear(&drawn.logits[m], CELLS * 4, n, n);
            let fitted = bilinear(&full, n, pw as usize, ph as usize);
            let file = format!("{}_{i}.png", input.out);
            masks.push(send(
                &fitted,
                pw,
                ph,
                file,
                drawn.iou[m],
                drawn.object_score,
            )?);
        }
        return Ok(Output {
            width: pw,
            height: ph,
            masks,
        });
    }

    let mut kept: Vec<Memory> = Vec::new();
    let (mut drawn, mut features) = (drawn, seen.features);
    for i in 0..count {
        if i > 0 {
            let seen = model.see(pixels(i)?).await?;
            let image = model
                .recall(seen.features.clone(), &kept, count as usize)
                .await?;
            drawn = model
                .draw(image, &seen.high_res, &[[0.0, 0.0, -1.0]; 2])
                .await?;
            features = seen.features;
        }
        // A click alone is ambiguous, as a frame with no prompt is; the
        // pointer of a mask of its own prompt is the one-mask token's.
        let (m, token) = if i > 0 || prompts.len() == 2 {
            (drawn.best(), drawn.best())
        } else {
            (drawn.surest(), 0)
        };
        let absent = drawn.object_score <= 0.0;
        if absent {
            drawn.logits[m].fill(-1024.0);
        }
        let logits = &drawn.logits[m];
        let fitted = bilinear(logits, CELLS * 4, pw as usize, ph as usize);
        let file = format!("{}_{i}.png", input.out);
        masks.push(send(
            &fitted,
            pw,
            ph,
            file,
            drawn.iou[m],
            drawn.object_score,
        )?);
        if i + 1 == count {
            break;
        }
        let mask = |v: f32| match i {
            0 => f32::from(u8::from(v > 0.0)),
            _ => 1.0 / (1.0 + (-v).exp()),
        };
        kept.push(Memory {
            cells: model.remember(&features, mask, logits).await?,
            pointer: drawn.pointers[token].clone(),
            absent,
        });
    }
    Ok(Output {
        width: pw,
        height: ph,
        masks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Beside a frame each memory's 4,096 cells and its pointer's 4 rows: the
    /// prompted frame's and six more, and 15 more pointers.
    #[test]
    fn a_clip_no_pass_holds_is_refused_before_its_first_frame() {
        assert_eq!(widest_recall(1, 4), 0);
        assert_eq!(widest_recall(2, 4), 4100);
        assert_eq!(widest_recall(3, 4), 8200);
        assert_eq!(widest_recall(100, 4), 7 * 4096 + 16 * 4);
        let holding = |holds: u32| {
            move |kept: usize| {
                let takes = (CELLS * CELLS + kept) as u64;
                let short = kept > 0 && takes > u64::from(holds);
                Ok(short.then_some(Unheld {
                    takes,
                    holds,
                    of: "rows",
                }))
            }
        };
        for count in [1, 2] {
            assert_eq!(followed(count, 4, holding(10_240)), Ok(()));
        }
        let why = followed(3, 4, holding(10_240)).expect_err("a third frame");
        assert!(why.contains("a pass of 12296 rows, and this deployment holds 10240"));
        assert!(why.ends_with("send a clip of at most 2 frames"), "{why}");
        let why = followed(2, 4, holding(4096)).expect_err("one frame at most");
        assert!(why.contains("as pictures"));
        assert_eq!(followed(100, 4, holding(u32::MAX)), Ok(()));
    }
}
