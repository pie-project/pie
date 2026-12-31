//! Points of a scene's first picture followed through its others, by a model
//! that states `tracks`: each picture's features on a map (`maps`), then
//! `steps` passes of the tracker over every point in every picture, each
//! given what the maps hold about where the point is thought to be and
//! moving it. All here is in cells of the map, a pixel of the frame the
//! model reads over `down`.

use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::model::RowCount;
use serde::Deserialize;

/// The meta's `tracks`.
#[derive(Deserialize)]
pub struct Tracks {
    pub maps: super::Step,
    /// The pixels of the frame a cell of the map spans.
    pub down: u32,
    reading: String,
    output: String,
    steps: u32,
    /// The maps' halvings a point is looked for at, and the cells about it.
    levels: u32,
    radius: u32,
    /// The model's own tracks beside the points.
    beside: u32,
}

/// A picture's features, `side` cells square, `width` a cell.
pub struct Map {
    pub side: usize,
    pub width: usize,
    pub cells: Vec<f32>,
}

/// Where a point is in a picture, on its map.
#[derive(Clone, Copy)]
pub struct Place {
    pub at: [f32; 2],
    pub visibility: f32,
    pub confidence: f32,
}

impl Map {
    /// Half its side, each cell the mean of four; an odd last row and column
    /// fall away.
    fn halved(&self) -> Map {
        let (side, width) = (self.side / 2, self.width);
        let mut cells = Vec::with_capacity(side * side * width);
        for y in 0..side {
            for x in 0..side {
                let at = |dy: usize, dx: usize| {
                    &self.cells[((2 * y + dy) * self.side + 2 * x + dx) * width..][..width]
                };
                let (a, b, c, d) = (at(0, 0), at(0, 1), at(1, 0), at(1, 1));
                cells.extend((0..width).map(|k| (a[k] + b[k] + c[k] + d[k]) / 4.0));
            }
        }
        Map { side, width, cells }
    }

    /// The cells about `[x, y]` and the share of each, none outside the map.
    fn about(&self, [x, y]: [f32; 2]) -> impl Iterator<Item = (&[f32], f32)> {
        let (left, top) = (x.floor(), y.floor());
        [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
            .into_iter()
            .filter_map(move |(dx, dy)| {
                let (cx, cy) = (left + dx, top + dy);
                let share = (1.0 - (x - cx).abs()) * (1.0 - (y - cy).abs());
                let last = self.side as f32 - 1.0;
                let held = cx >= 0.0 && cy >= 0.0 && cx <= last && cy <= last;
                (held && share > 0.0).then(|| {
                    let cell = cy as usize * self.side + cx as usize;
                    (&self.cells[cell * self.width..][..self.width], share)
                })
            })
    }

    /// The features at `at`, its nearest place on the map.
    fn sample(&self, at: [f32; 2]) -> Vec<f32> {
        let last = self.side as f32 - 1.0;
        let mut out = vec![0f32; self.width];
        for (cell, share) in self.about(at.map(|v| v.clamp(0.0, last))) {
            for (out, v) in out.iter_mut().zip(cell) {
                *out += share * v;
            }
        }
        out
    }
}

/// `x`'s then `y`'s sine and cosine, `width` columns each, at frequencies
/// evenly apart to a thousand.
fn waves(flow: [f32; 2], width: usize) -> impl Iterator<Item = f32> {
    flow.into_iter().flat_map(move |v| {
        (0..width / 2).flat_map(move |k| {
            let turn = v * (2 * k) as f32 * 1000.0 / width as f32;
            [turn.sin(), turn.cos()]
        })
    })
}

/// The embedding of where a point starts, `width` columns: half for `x` and
/// half for `y`, each the sines then the cosines of a cell's index, and
/// between two cells the mix of theirs.
fn placed(at: [f32; 2], side: usize, width: usize) -> Vec<f32> {
    let waves = width / 4;
    let mut out = Vec::with_capacity(width);
    for v in at {
        let v = v.clamp(0.0, side as f32 - 1.0);
        let (low, share) = (v.floor(), v - v.floor());
        for wave in [f32::sin, f32::cos] {
            for k in 0..waves {
                let rate = 1.0 / 10000f32.powf(k as f32 / waves as f32);
                out.push(wave(low * rate) * (1.0 - share) + wave((low + 1.0) * rate) * share);
            }
        }
    }
    out
}

impl Tracks {
    /// The map of a picture of `grid`, off its patches' `features`.
    pub async fn map(&self, grid: (u32, u32), features: &[f32], pipe: &Pipeline) -> Result<Map> {
        let lane = Lane::of(&self.maps.reading)?;
        let wide = lane.input(&self.maps.input)?.width;
        // (a frame is square, and so are its patches' grid and its map)
        let patches = (features.len() as u32 / wide).isqrt();
        let side = grid.0 / self.down;
        if grid.0 != grid.1 || patches * patches * wide != features.len() as u32 {
            return Err(format!(
                "the tracker follows points on square frames, not {grid:?}"
            ));
        }
        let features = Channel::from_shaped([patches, patches, wide], features);
        let cells = lane
            .fire(
                &[(&self.maps.input, &features)],
                &[(&self.maps.output, side * side)],
                pipe,
            )
            .await?
            .remove(0);
        Ok(Map {
            side: side as usize,
            width: lane.width(&self.maps.output)? as usize,
            cells,
        })
    }

    /// The most points a pass over `frames` pictures holds beside the
    /// model's own tracks: `None` where the model states no bound.
    pub fn most(&self, frames: usize) -> Result<Option<usize>> {
        let lane = Lane::of(&self.reading)?;
        let rows = lane.input("flow")?.rows.and_then(RowCount::most);
        let Some(rows) = rows else {
            return Ok(None);
        };
        match (rows as usize / frames).checked_sub(self.beside as usize) {
            Some(points) if points > 0 => Ok(Some(points)),
            _ => Err(format!(
                "a point is followed through {} pictures at most, not {frames}",
                rows / (self.beside + 1)
            )),
        }
    }

    /// Where each of `points`, places on the first of `maps`, is on each:
    /// a row a map. `frame` is the side of the frame the model reads. More
    /// points than a pass holds are followed in groups, each on its own.
    pub async fn follow(
        &self,
        maps: Vec<Map>,
        points: &[[f32; 2]],
        frame: u32,
        pipe: &Pipeline,
    ) -> Result<Vec<Vec<Place>>> {
        let most = self.most(maps.len())?.unwrap_or(points.len());
        let levels: Vec<Vec<Map>> = maps
            .into_iter()
            .map(|map| {
                let mut levels = vec![map];
                for _ in 1..self.levels {
                    levels.push(levels[levels.len() - 1].halved());
                }
                levels
            })
            .collect();
        let mut places = vec![Vec::new(); levels.len()];
        for group in points.chunks(most) {
            let found = self.follow_group(&levels, group, frame, pipe).await?;
            for (places, found) in places.iter_mut().zip(found) {
                places.extend(found);
            }
        }
        Ok(places)
    }

    /// [`Tracks::follow`] of points one pass holds, over each map's halvings.
    async fn follow_group(
        &self,
        maps: &[Vec<Map>],
        points: &[[f32; 2]],
        frame: u32,
        pipe: &Pipeline,
    ) -> Result<Vec<Vec<Place>>> {
        let lane = Lane::of(&self.reading)?;
        let first = &maps[0][0];
        let (side, width) = (first.side, first.width);
        let (frames, held) = (maps.len(), points.len());
        let tracks = held + self.beside as usize;
        let wide = |name: &str| lane.input(name).map(|input| input.width as usize);
        let (flow_w, place_w) = (wide("flow")?, wide("place")?);
        let corr_w = (self.levels * (2 * self.radius + 1).pow(2)) as usize;
        if flow_w < 4 {
            return Err(format!(
                "the tracker reads {flow_w} columns of flow, too few"
            ));
        }

        let own: Vec<Vec<f32>> = points.iter().map(|&at| first.sample(at)).collect();
        let starts: Vec<Vec<f32>> = (points.iter())
            .map(|&at| placed(at, side, place_w))
            .collect();

        let mut at: Vec<[f32; 2]> = points.repeat(frames);
        let mut features: Vec<Vec<f32>> = (0..frames).flat_map(|_| own.clone()).collect();
        let mut seen = vec![[0f32; 2]; frames * held];
        let reach = self.radius as i32;
        for _ in 0..self.steps {
            let all = frames * tracks;
            let (mut flow, mut like) = (
                Vec::with_capacity(all * flow_w),
                Vec::with_capacity(all * corr_w),
            );
            let (mut had, mut place) = (
                Vec::with_capacity(all * width),
                Vec::with_capacity(all * place_w),
            );
            let (mut later, mut beside) = (Vec::with_capacity(all), Vec::with_capacity(all));
            for (f, levels) in maps.iter().enumerate() {
                for p in 0..held {
                    let row = f * held + p;
                    let moved = [0, 1].map(|c| at[row][c] - at[p][c]);
                    let part = moved.map(|v| v / frame as f32);
                    flow.extend(waves(moved, (flow_w - 4) / 2).chain(part).chain(part));
                    for (level, map) in levels.iter().enumerate() {
                        let scale = (1u32 << level) as f32;
                        let [x, y] = at[row].map(|v| v / scale);
                        for dx in -reach..=reach {
                            for dy in -reach..=reach {
                                let near = map.about([x + dx as f32, y + dy as f32]);
                                let near: f32 = near
                                    .map(|(cell, share)| {
                                        let dot = cell.iter().zip(&features[row]);
                                        share * dot.map(|(a, b)| a * b).sum::<f32>()
                                    })
                                    .sum();
                                like.push(near / (width as f32).sqrt());
                            }
                        }
                    }
                    had.extend_from_slice(&features[row]);
                    place.extend_from_slice(&starts[p]);
                    beside.push(0.0);
                }
                // (the model's own tracks are given nothing else)
                beside.extend((1..=self.beside).map(|track| track as f32));
                let rows = beside.len();
                flow.resize(rows * flow_w, 0.0);
                like.resize(rows * corr_w, 0.0);
                had.resize(rows * width, 0.0);
                place.resize(rows * place_w, 0.0);
                later.resize(rows, f32::from(u8::from(f > 0)));
            }
            let clip = |width: usize, rows: Vec<f32>| {
                Channel::from_shaped([1, frames as u32, tracks as u32, width as u32], rows)
            };
            let given = [
                ("flow", clip(flow_w, flow)),
                ("correlation", clip(corr_w, like)),
                ("features", clip(width, had)),
                ("place", clip(place_w, place)),
                ("later", clip(1, later)),
                ("virtual", clip(1, beside)),
            ];
            let out = lane
                .fire(
                    &given.each_ref().map(|(name, rows)| (*name, rows)),
                    &[(&self.output, (frames * tracks) as u32)],
                    pipe,
                )
                .await?
                .remove(0);
            for (r, out) in out.chunks_exact(2 + width + 2).enumerate() {
                let (f, p) = (r / tracks, r % tracks);
                if p >= held {
                    continue;
                }
                let row = f * held + p;
                // (the first picture's points are where they were given)
                if f > 0 {
                    at[row] = [at[row][0] + out[0], at[row][1] + out[1]];
                }
                features[row].copy_from_slice(&out[2..2 + width]);
                seen[row] = [out[2 + width], out[3 + width]];
            }
        }
        let places: Vec<Place> = (at.into_iter().zip(seen))
            .map(|(at, [visibility, confidence])| Place {
                at,
                visibility,
                confidence,
            })
            .collect();
        Ok(places.chunks(held).map(<[Place]>::to_vec).collect())
    }
}
