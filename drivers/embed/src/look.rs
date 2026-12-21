//! How the model reads a picture: the reading that takes its pixels, found
//! by its lane's shape, and the size the pixels are read at, as the model's
//! `meta` states it (`image`):
//!
//! ```json
//! {"image": {"resize": {"height": 224, "width": 224}, "filter": "bilinear"}}
//! {"image": {"resize": {"shortest_edge": 224}, "crop": {"height": 224, "width": 224},
//!            "filter": "bicubic"}}
//! ```
//!
//! `resize` stretches a picture to a size, or scales it, aspect kept, until
//! its shorter side is `shortest_edge` (the longer one floored to a pixel);
//! `crop`, where stated, then cuts that window out of its center. `filter`
//! is the resampling the host's `resize` names (`bilinear`, `bicubic`,
//! ...). The host decodes, resizes and crops; the pixels it hands the model
//! are in [-1, 1], and any normalization past that is the model's own.
//!
//! A model may read a picture in two readings ([`Seeing::Two`]): one cuts
//! the pixels into rows, one a `patch`-pixel square, which the other reads
//! after `lead` rows of its own (a class token's); `image` then states
//! `patch` and `lead`. Where that reading also takes a `grid`, one
//! `[rows, columns]` a lane, it is given the patches' grid.
//!
//! Pictures go to the device in groups, as texts do; `patch`, where a
//! model of one reading states it, counts a picture's rows for its group
//! (unstated, a picture is a fire's own).

use inferlet::media;
use inferlet::model::{self, InputAxis, LaneDecl};
use serde_json::Value;

/// One reading of the model: the switch that selects it (none for a model
/// of one path) and its lane.
pub struct Reading {
    pub switch: Option<(String, String)>,
    pub lane: LaneDecl,
}

impl Reading {
    /// Every reading the model binds, one a value of each switch it states;
    /// its one lane where it states none.
    pub fn all() -> Vec<Reading> {
        let switches = model::switches();
        if switches.is_empty() {
            return model::lane_of(&[])
                .map(|lane| Reading { switch: None, lane })
                .into_iter()
                .collect();
        }
        switches
            .iter()
            .flat_map(|decl| {
                decl.values.iter().filter_map(|value| {
                    model::lane_of(&[(decl.name.as_str(), value.as_str())])
                        .ok()
                        .map(|lane| Reading {
                            switch: Some((decl.name.clone(), value.clone())),
                            lane,
                        })
                })
            })
            .collect()
    }

    /// Its `embeddings` output's width, where it writes one.
    pub fn width(&self) -> Option<u32> {
        self.lane
            .outputs
            .iter()
            .find(|o| o.name == "embeddings")
            .map(|o| o.width)
    }

    /// Whether it reads tokens.
    pub fn embeds(&self) -> bool {
        self.lane.embeds
    }

    /// The input it reads a picture's pixels by: its one input, of three
    /// channels on the voxel axis.
    pub fn pixels(&self) -> Option<&str> {
        match self.lane.inputs.as_slice() {
            [input] if input.axis == InputAxis::Voxel && input.width == 3 => {
                Some(input.name.as_str())
            }
            _ => None,
        }
    }
}

/// The input a reading after a stem takes the patches' grid by: one
/// `[rows, columns]` a lane.
pub const GRID: &str = "grid";

/// The readings a picture is seen by.
pub enum Seeing<'a> {
    /// One reading takes its pixels and writes `embeddings`.
    One(&'a Reading),
    /// `stem` takes its pixels and writes them as the rows `rows` names,
    /// `width` wide, which `then` reads by an input of that name (and the
    /// patches' grid by `grid`, where it reads one) and writes
    /// `embeddings`.
    Two {
        stem: &'a Reading,
        rows: String,
        width: u32,
        then: &'a Reading,
        grid: bool,
    },
}

impl<'a> Seeing<'a> {
    /// How `readings` see a picture, where one of them takes pixels.
    pub fn of(readings: &'a [Reading]) -> Option<Seeing<'a>> {
        let stems = readings.iter().filter(|r| r.pixels().is_some());
        for stem in stems {
            if stem.width().is_some() {
                return Some(Seeing::One(stem));
            }
            for out in &stem.lane.outputs {
                let reads = |r: &Reading| {
                    let mut rows = false;
                    let mut grid = false;
                    for input in &r.lane.inputs {
                        if input.name == out.name
                            && input.axis == InputAxis::Row
                            && input.width == out.width
                        {
                            rows = true;
                        } else if input.name == GRID
                            && input.axis == InputAxis::Lane
                            && input.width == 2
                        {
                            grid = true;
                        } else {
                            return None;
                        }
                    }
                    rows.then_some(grid)
                };
                let then = readings
                    .iter()
                    .filter(|r| r.width().is_some())
                    .find_map(|r| reads(r).map(|grid| (r, grid)));
                if let Some((then, grid)) = then {
                    return Some(Seeing::Two {
                        stem,
                        rows: out.name.clone(),
                        width: out.width,
                        then,
                        grid,
                    });
                }
            }
        }
        None
    }

    /// The reading that writes the picture's `embeddings`.
    pub fn last(&self) -> &'a Reading {
        match self {
            Seeing::One(reading) => reading,
            Seeing::Two { then, .. } => then,
        }
    }
}

/// The size a picture is resampled to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resize {
    /// Exactly `height` by `width`, aspect not kept.
    Exact { height: u32, width: u32 },
    /// Aspect kept, the shorter side this long.
    ShortestEdge(u32),
}

/// How the model's pictures are sized, as its meta states.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Look {
    pub resize: Resize,
    /// `(height, width)` cut from the center after the resize.
    pub crop: Option<(u32, u32)>,
    pub filter: media::Filter,
    /// The side of the square a stem cuts the pixels into, one row each.
    pub patch: Option<u32>,
    /// The rows the reading after a stem reads ahead of its rows.
    pub lead: u32,
}

fn side(v: Option<&Value>, what: &str) -> Result<u32, String> {
    v.and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| format!("the model's `image.{what}` is a count of pixels"))
}

fn size(v: &Value, what: &str) -> Result<(u32, u32), String> {
    Ok((
        side(v.get("height"), &format!("{what}.height"))?,
        side(v.get("width"), &format!("{what}.width"))?,
    ))
}

fn filter(name: &str) -> Result<media::Filter, String> {
    Ok(match name {
        "box" => media::Filter::Box,
        "bilinear" => media::Filter::Bilinear,
        "hamming" => media::Filter::Hamming,
        "bicubic" => media::Filter::Bicubic,
        "lanczos" => media::Filter::Lanczos,
        "bilinear_no_antialias" => media::Filter::BilinearNoAntialias,
        other => {
            return Err(format!(
                "the model's `image.filter` names no filter: `{other}`"
            ));
        }
    })
}

impl Look {
    /// The `image` of a model's `meta`.
    pub fn of_meta(meta: &Value) -> Result<Look, String> {
        let image = meta
            .get("image")
            .ok_or("the model's meta states no `image`: how its pictures are sized")?;
        let resize = image
            .get("resize")
            .ok_or("the model's `image` states no `resize`")?;
        let resize = match resize.get("shortest_edge") {
            Some(edge) => Resize::ShortestEdge(side(Some(edge), "resize.shortest_edge")?),
            None => {
                let (height, width) = size(resize, "resize")?;
                Resize::Exact { height, width }
            }
        };
        let crop = image.get("crop").map(|c| size(c, "crop")).transpose()?;
        let filter = filter(
            image
                .get("filter")
                .and_then(Value::as_str)
                .ok_or("the model's `image` states no `filter`")?,
        )?;
        let patch = image
            .get("patch")
            .map(|p| side(Some(p), "patch"))
            .transpose()?;
        let lead = match image.get("lead") {
            None => 0,
            Some(v) => v
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or("the model's `image.lead` is a count of rows")?,
        };
        Ok(Look {
            resize,
            crop,
            filter,
            patch,
            lead,
        })
    }

    /// The `(height, width)` an `h` × `w` picture is resampled to.
    pub fn resized(&self, h: u32, w: u32) -> (u32, u32) {
        match self.resize {
            Resize::Exact { height, width } => (height, width),
            Resize::ShortestEdge(edge) => {
                let (short, long) = (h.min(w), h.max(w));
                let long = ((u64::from(edge) * u64::from(long)) / u64::from(short)) as u32;
                if h <= w { (edge, long) } else { (long, edge) }
            }
        }
    }

    /// The window `(top, left, height, width)` cut from a picture resampled
    /// to `h` × `w`: its center, a half pixel to the top left.
    pub fn window(&self, h: u32, w: u32) -> Option<(u32, u32, u32, u32)> {
        self.crop
            .map(|(ch, cw)| (h.saturating_sub(ch) / 2, w.saturating_sub(cw) / 2, ch, cw))
    }

    /// The picture of `bytes`, decoded (its first frame), resampled and
    /// cropped as the model reads it.
    pub fn frames(&self, bytes: &[u8]) -> Result<media::Frames, String> {
        let blob = inferlet::frames::Blob::from_bytes(bytes, "");
        let mut frames = media::Frames::decode(&blob).map_err(|e| format!("image: {e}"))?;
        if frames.count() > 1 {
            frames = frames.frame(0).map_err(|e| format!("image: {e}"))?;
        }
        let (h, w) = self.resized(frames.height(), frames.width());
        if (h, w) != (frames.height(), frames.width()) {
            frames = frames
                .resize(w, h, self.filter)
                .map_err(|e| format!("image: {e}"))?;
        }
        if let Some((top, left, ch, cw)) = self.window(h, w) {
            frames = frames
                .crop(left as i32, top as i32, cw, ch, (0, 0, 0))
                .map_err(|e| format!("image: {e}"))?;
        }
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_look_is_read_from_the_model_s_meta() {
        let look = Look::of_meta(&json!({"image": {
            "resize": {"height": 224, "width": 224}, "filter": "bilinear"
        }}))
        .unwrap();
        assert_eq!(look.resized(480, 640), (224, 224));
        assert_eq!(look.window(224, 224), None);
        let look = Look::of_meta(&json!({"image": {
            "resize": {"shortest_edge": 224},
            "crop": {"height": 224, "width": 224},
            "filter": "bicubic"
        }}))
        .unwrap();
        assert_eq!(look.filter, media::Filter::Bicubic);
        assert_eq!((look.patch, look.lead), (None, 0));
        // 640 * 224 / 480 = 298.67, floored.
        assert_eq!(look.resized(480, 640), (224, 298));
        assert_eq!(look.resized(641, 480), (299, 224));
        assert_eq!(look.window(224, 298), Some((0, 37, 224, 224)));
        for (meta, why) in [
            (json!({}), "states no `image`"),
            (json!({"image": {"filter": "bilinear"}}), "no `resize`"),
            (
                json!({"image": {"resize": {"height": 0, "width": 1}, "filter": "box"}}),
                "`image.resize.height`",
            ),
            (
                json!({"image": {"resize": {"shortest_edge": 8}, "filter": "nearest"}}),
                "`nearest`",
            ),
        ] {
            let e = Look::of_meta(&meta).unwrap_err();
            assert!(e.contains(why), "{meta}: {e}");
        }
    }
}
