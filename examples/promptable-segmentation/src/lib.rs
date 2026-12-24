//! Promptable segmentation: an image and point or box prompts in, the masks
//! the model draws for them out (PNG, the picture's size) with their
//! predicted IoU.
//!
//! The model is read by its readings, as `models/sam2.poem` states them:
//! `vision` (the resized, normalized `pixels` to the frame's `embeddings`
//! and `high_res` skips), `mask.decode` (a group of a `tokens` lane, the
//! output tokens and the prompt rows `[x, y, label]`, and an `image` lane,
//! the embeddings, to the tokens' `mask_heads` and the `image_tokens`) and
//! `mask.upscale` (the image tokens beside the skips to the
//! `mask_features`). A mask's logits are its hypernetwork's weights over
//! the mask features, upsampled bilinearly to the picture.

use inferlet::eta::prelude::*;
use inferlet::frames::{Frames, ImageFormat};
use inferlet::media::Filter;
use serde::{Deserialize, Serialize};

/// The side the model reads every picture at: the release's code resizes
/// each to it (`SAM2Transforms`, its `image_size`), and the model's position
/// table is its grid, so it refuses a picture of any other size.
const SIDE: u32 = 1024;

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
    iou: f32,
    area: u64,
}

#[derive(Serialize)]
struct Output {
    width: u32,
    height: u32,
    object_score: f32,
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

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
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
    let size = SIDE;
    let rgb = picture
        .resize(size, size, Filter::Bilinear)
        .and_then(|f| f.encode(ImageFormat::RawRgb8, None))
        .map_err(|e| format!("image: {e}"))?
        .bytes();
    let pixels: Vec<f32> = rgb
        .iter()
        .enumerate()
        .map(|(i, &b)| (f32::from(b) / 255.0 - input.mean[i % 3]) / input.std[i % 3])
        .collect();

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

    let vision = [("reading", "vision")];
    let side = size / 16;
    let cells = side * side;
    let emb_w = width_of(&vision, "embeddings")?;
    let hr_w = width_of(&vision, "high_res")?;
    let heads_w = width_of(
        &[("reading", "mask.decode"), ("stream", "tokens")],
        "mask_heads",
    )?;
    let feat_w = width_of(&[("reading", "mask.upscale")], "mask_features")?;
    // A `mask_heads` row: a hypernetwork and an IoU a mask, the object
    // score and the object pointer (the embeddings' width). The output
    // tokens `mask.decode` leads each request with: object score, IoU and
    // a token a mask.
    let mask_tokens = heads_w.saturating_sub(1 + emb_w) / (feat_w + 1);
    if mask_tokens == 0 || mask_tokens * (feat_w + 1) + 1 + emb_w != heads_w {
        return Err(format!(
            "mask_heads of {heads_w} is no hypernetwork and IoU a mask"
        ));
    }
    let (output_tokens, mask_count) = (2 + mask_tokens, mask_tokens as usize);

    let frame = fire(
        |pass| {
            pass.switch(0, "reading", "vision")?;
            let ch = Channel::from_shaped([size, size, 3], pixels);
            pass.input(0, "pixels", &ch)?;
            Ok(vec![ch])
        },
        &[
            (0, "embeddings", cells, emb_w),
            (0, "high_res", cells, hr_w),
        ],
    )
    .await?;
    let (embeddings, high_res) = (&frame[0], &frame[1]);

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
            let image = Channel::from_shaped([cells, emb_w], embeddings.clone());
            pass.input(0, "prompts", &prompts)?;
            pass.input(1, "image", &image)?;
            let readout = Channel::from((0..output_tokens).collect::<Vec<u32>>());
            pass.readout(&readout)?;
            Ok(vec![prompts, image, readout])
        },
        &[
            (0, "mask_heads", output_tokens, heads_w),
            (1, "image_tokens", cells, emb_w),
        ],
    )
    .await?;
    let (heads, tokens) = (&decoded[0], &decoded[1]);

    let mut packed = Vec::with_capacity((cells * (emb_w + hr_w)) as usize);
    for cell in 0..cells as usize {
        packed.extend_from_slice(&tokens[cell * emb_w as usize..][..emb_w as usize]);
        packed.extend_from_slice(&high_res[cell * hr_w as usize..][..hr_w as usize]);
    }
    let up = side * 4;
    let features = fire(
        |pass| {
            pass.switch(0, "reading", "mask.upscale")?;
            let ch = Channel::from_shaped([side, side, emb_w + hr_w], packed);
            pass.input(0, "features", &ch)?;
            Ok(vec![ch])
        },
        &[(0, "mask_features", up * up, feat_w)],
    )
    .await?
    .remove(0);

    // Each mask token's hypernetwork, its IoU and the object score, as
    // `mask_heads` lays a row: the four hypernetworks, the IoU head, the
    // object-score head.
    let fw = feat_w as usize;
    let row = |t: usize| &heads[t * heads_w as usize..][..heads_w as usize];
    let iou: Vec<f32> = row(1)[mask_count * fw..][..mask_count].to_vec();
    let object_score = row(0)[mask_count * fw + mask_count];
    let logits: Vec<Vec<f32>> = (0..mask_count)
        .map(|m| {
            let hyper = &row(2 + m)[m * fw..][..fw];
            features
                .chunks_exact(fw)
                .map(|f| f.iter().zip(hyper).map(|(a, b)| a * b).sum())
                .collect()
        })
        .collect();
    let picked: Vec<usize> = if input.multimask {
        vec![1, 2, 3]
    } else if stability(&logits[0], 0.05) >= 0.98 {
        vec![0]
    } else {
        let best = (1..mask_count)
            .max_by(|&a, &b| iou[a].total_cmp(&iou[b]))
            .unwrap_or(1);
        vec![best]
    };

    let mut masks = Vec::new();
    for (i, &m) in picked.iter().enumerate() {
        let full = bilinear(&logits[m], up as usize, size as usize, size as usize);
        let fitted = bilinear(&full, size as usize, pw as usize, ph as usize);
        let rgb: Vec<u8> = fitted
            .iter()
            .flat_map(|&v| [if v > 0.0 { 255u8 } else { 0 }; 3])
            .collect();
        let area = fitted.iter().filter(|&&v| v > 0.0).count() as u64;
        let png = Frames::from_rgb8(&rgb, pw, ph, 1, 0.0)
            .and_then(|f| f.encode(ImageFormat::Png, None))
            .map_err(|e| format!("mask: {e}"))?;
        let file = format!("{}_{i}.png", input.out);
        inferlet::session::send_file(&png, Some(&file));
        masks.push(Mask {
            file,
            iou: iou[m],
            area,
        });
    }
    Ok(Output {
        width: pw,
        height: ph,
        object_score,
        masks,
    })
}
