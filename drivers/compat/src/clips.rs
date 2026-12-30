//! What a model makes of a video in a chat, as its program's `meta.video`
//! states it (`models/lib/clips.poem` says how): the frames its release
//! reads, at the size it reads them, each group of them a picture of the
//! message, and between them the time and the tokens its release writes. A
//! template then writes both where the client put the video, as it writes
//! any picture and text. A model whose meta states none takes no video.

use std::rc::Rc;

use inferlet::media;
use inferlet::pieces::Mark;
use serde::Deserialize;

use crate::request::{Group, Message, Pace, Part, Still, Video};
use crate::vision::Frame;

/// The header a reply to a video with sound says of it: `unheard`, as the
/// releases served here read a video's frames alone unless they are sent its
/// sound beside it.
pub const SOUND: &str = "x-video-sound";

/// Which of a clip's frames are read.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Sampled {
    /// `fps` a second, `least` to `most` and no more than there are, evenly
    /// from the first to the last, each to the nearest; or, `cut`, their
    /// count raised to a whole one, each cut down to a frame, none twice.
    Spread {
        fps: f64,
        least: u32,
        most: u32,
        #[serde(default)]
        cut: bool,
    },
    /// `fps` a second, at most `most`, whole groups of them, evenly from the
    /// first to the last, each cut down to a frame.
    Grouped { fps: f64, most: u32 },
    /// The first frame at or past each `1 / fps` of a second, at most
    /// `most`, the last again where they are odd.
    Paced { fps: f64, most: u32 },
    /// The first of each of `frames` equal parts, or of `fps` a second,
    /// `least` to `most` where it states them.
    Even {
        #[serde(default)]
        frames: Option<u32>,
        #[serde(default)]
        fps: Option<f64>,
        #[serde(default)]
        least: Option<u32>,
        #[serde(default)]
        most: Option<u32>,
    },
}

/// The rate a clip that states none is taken at, as the processors do.
const UNSTATED: f64 = 24.0;

/// `count` numbers from 0 to `last`, evenly, as numpy's `linspace`.
fn linspace(last: u32, count: u32) -> impl Iterator<Item = f64> {
    let step = f64::from(last) / f64::from(count.max(2) - 1);
    (0..count).map(move |i| match i + 1 == count && count > 1 {
        true => f64::from(last),
        false => f64::from(i) * step,
    })
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
impl Sampled {
    /// This rule at the rate or the count a request states.
    fn asked(self, by: Pace, total: u32, rate: f64) -> Sampled {
        // (so many frames are as many a second as makes them)
        let by_count = by
            .frames
            .map(|n| f64::from(n) * rate / f64::from(total.max(1)));
        let (Some(own), cap) = (by_count.map(|r| r * (1.0 + 1e-9)).or(by.fps), by.frames) else {
            return self;
        };
        match self {
            Sampled::Spread {
                least, most, cut, ..
            } => Sampled::Spread {
                cut,
                fps: own,
                least: cap.unwrap_or(least).min(least),
                most: cap.unwrap_or(most).min(most),
            },
            Sampled::Grouped { most, .. } => Sampled::Grouped {
                fps: own,
                most: cap.unwrap_or(most).min(most),
            },
            Sampled::Paced { most, .. } => Sampled::Paced {
                fps: own,
                most: cap.unwrap_or(most).min(most),
            },
            Sampled::Even { least, most, .. } => Sampled::Even {
                frames: cap,
                fps: by.fps,
                least: least.map(|least| cap.unwrap_or(least).min(least)),
                most,
            },
        }
    }

    /// The frames read of a clip of `total` at `rate` a second, `together` a
    /// group: computed as the processors compute them, in their floats.
    #[must_use]
    pub fn of(self, total: u32, rate: f64, together: u32) -> Vec<u32> {
        let last = total.saturating_sub(1);
        match self {
            Sampled::Spread {
                fps,
                least,
                most,
                cut,
            } => {
                let seconds = f64::from(total) / rate;
                let count = match cut {
                    true => (seconds * fps - 1e-6).ceil() as u32,
                    false => (seconds * fps) as u32,
                };
                let count = count.max(least).min(most).min(total);
                let whole = |x: f64| match cut {
                    true => x as u32,
                    false => x.round_ties_even() as u32,
                };
                let mut at: Vec<u32> = linspace(last, count).map(whole).collect();
                if cut {
                    at.dedup();
                }
                at
            }
            Sampled::Grouped { fps, most } => {
                let count = ((f64::from(total) * fps / rate) as u32)
                    .min(most)
                    .min(total);
                let count = (count / together * together).max(together).min(total);
                // As torch's `linspace`: single floats, from either end.
                let step = last as f32 / (count.max(2) - 1) as f32;
                let at = (0..count).map(|i| match i < count / 2 || count == 1 {
                    true => (step * i as f32) as u32,
                    false => (last as f32 - step * (count - 1 - i) as f32) as u32,
                });
                at.collect()
            }
            Sampled::Paced { fps, most } => paced(total, rate, fps, most),
            Sampled::Even {
                frames,
                fps,
                least,
                most,
            } => {
                let count = match (frames, fps) {
                    (Some(frames), _) => frames,
                    (None, Some(fps)) => (f64::from(total) / rate * fps) as u32,
                    (None, None) => total,
                };
                let count = count.max(least.unwrap_or(1)).min(most.unwrap_or(count));
                let count = count.clamp(1, total.max(1));
                (0..count)
                    .map(|i| (u64::from(i) * u64::from(total) / u64::from(count)) as u32)
                    .collect()
            }
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn paced(total: u32, rate: f64, fps: f64, most: u32) -> Vec<u32> {
    let duration = f64::from(total) / rate;
    // (one at least: the processor makes none of a clip of a moment)
    let wanted = ((duration * fps) as u32).clamp(1, most);
    let last = total.saturating_sub(1);
    // (`dtype = int`: each cut down)
    let even = |from: u32, to: u32| -> Vec<u32> {
        linspace(to - from, wanted)
            .map(|x| (f64::from(from) + x) as u32)
            .collect()
    };
    let mut at = Vec::new();
    if total < wanted {
        at = even(0, last);
    } else {
        let (each, tick, end) = (1.0 / rate, 1.0 / fps, duration.trunc());
        let mut next = 0.0;
        for i in 0..total {
            if f64::from(i) * each >= next {
                next += tick;
                at.push(i);
                if next >= end {
                    break;
                }
            }
        }
    }
    if (at.len() as u32) < wanted {
        at = even(
            at.first().copied().unwrap_or(0),
            at.last().copied().unwrap_or(last),
        );
    } else if at.len() as u32 > wanted {
        at = even(0, last);
    }
    at.dedup();
    if at.len() % 2 == 1 {
        at.extend(at.last().copied());
    }
    at
}

/// A group's time, as its release writes it.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Stamp {
    pub text: String,
    pub middle: bool,
    pub after: bool,
}

impl Stamp {
    /// The text at `seconds`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn at(&self, seconds: f64) -> String {
        let whole = seconds as u64;
        let (h, m, s) = (whole / 3600 % 24, whole / 60 % 60, whole % 60);
        let ms = (seconds.fract() * 1000.0) as u32;
        self.text
            .replace("{hms}", &format!("{h:02}:{m:02}:{s:02}.{ms:03}"))
            .replace("{mm}", &format!("{:02}", whole / 60))
            .replace("{ss}", &format!("{s:02}"))
            .replace("{s2}", &format!("{seconds:.2}"))
            .replace("{s}", &format!("{seconds:.1}"))
    }
}

/// A group its tower reads by itself.
const fn alone() -> u32 {
    1
}

/// What `meta.video` states.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Eye {
    pub sampled: Sampled,
    pub together: u32,
    /// The groups its tower reads together, one run of the prompt.
    #[serde(default = "alone")]
    pub run: u32,
    pub frame: Frame,
    #[serde(default)]
    pub whole: bool,
    /// A conversation's videos share the most frames of `sampled`, by their
    /// length, and the most pixels of `frame`, by their volume.
    #[serde(default)]
    pub budget: bool,
    #[serde(deserialize_with = "crate::look::named")]
    pub filter: media::Filter,
    #[serde(default)]
    pub open: String,
    #[serde(default)]
    pub between: String,
    #[serde(default)]
    pub close: String,
    #[serde(default)]
    pub stamp: Stamp,
    pub span: [String; 3],
}

impl Eye {
    /// The bound model's, or why it takes no video: `meta.video` may say so
    /// in place of an eye.
    ///
    /// # Errors
    ///
    /// A `meta.video` that does not read.
    pub fn of_model() -> Result<Result<Eye, String>, String> {
        let meta = inferlet::meta::meta_value()?;
        match meta.get("video") {
            None => Ok(Err("this model takes no video".into())),
            Some(serde_json::Value::String(why)) => {
                Ok(Err(format!("this model takes no video: {why}")))
            }
            Some(video) => Eye::stated(video).map(Ok),
        }
    }

    /// # Errors
    ///
    /// One that does not read.
    pub fn stated(video: &serde_json::Value) -> Result<Eye, String> {
        let bad = |why: String| format!("the model's `meta.video` does not read: {why}");
        let eye: Eye = serde_json::from_value(video.clone()).map_err(|e| bad(e.to_string()))?;
        if eye.together == 0 || eye.run == 0 {
            return Err(bad("`together` and `run` are counts above zero".into()));
        }
        Ok(eye)
    }

    /// The seconds of each group of the frames `at`.
    fn times(&self, at: &[u32], rate: f64) -> Vec<f64> {
        let seconds = |i: u32| f64::from(i) / rate;
        let groups = at.chunks(self.together as usize);
        groups
            .map(|group| match (self.stamp.middle, group) {
                // (a short group's last is its frame again)
                (true, [first, .., last]) => f64::midpoint(seconds(*first), seconds(*last)),
                (_, group) => seconds(group[0]),
            })
            .collect()
    }

    /// A video of groups at `times`, the first the message's `first`th
    /// picture, as its release writes it.
    fn written(&self, times: &[f64], first: usize) -> Vec<Part> {
        let said = |text: &str| Part::Said(Mark::Control, text.to_string());
        let mut parts = vec![said(&self.open)];
        for (i, &seconds) in times.iter().enumerate() {
            if i > 0 {
                parts.push(said(&self.between));
            }
            let (stamp, picture) = (said(&self.stamp.at(seconds)), Part::Image(first + i));
            parts.extend(match self.stamp.after {
                true => [picture, stamp],
                false => [stamp, picture],
            });
        }
        parts.push(said(&self.close));
        parts.retain(|part| !matches!(part, Part::Said(_, text) if text.is_empty()));
        parts
    }

    /// `video` as the parts of a message, its groups' frames pushed onto
    /// `images`, and whether it holds sound.
    fn read(
        &self,
        video: &Video,
        share: Option<&Share>,
        images: &mut Vec<Still>,
    ) -> Result<(Vec<Part>, bool), String> {
        let refused = |why: String| format!("video: {why}");
        let blob = inferlet::frames::Blob::from_bytes(&video.bytes, "");
        let clip = media::Clip::open(&blob).map_err(refused)?;
        let (total, size) = (clip.count(), (clip.height(), clip.width()));
        let rate = Some(clip.fps())
            .filter(|&fps| fps > 0.0)
            .unwrap_or(UNSTATED);
        let (at, frame) = match share {
            Some(share) => (share.at.clone(), self.frame.within(share.pixels)),
            None => {
                let sampled = self.sampled.asked(video.pace, total, rate);
                (sampled.of(total, rate, self.together), self.frame.clone())
            }
        };
        // A group past the clip's last frame is that frame again.
        let count = (at.len() as u32).next_multiple_of(self.together);
        // A pass holds a run whole.
        let run = self.run.min(count / self.together).max(1);
        let blocks = match inferlet::model::max_picture_blocks() {
            0 => 0,
            blocks => (blocks / run).max(1),
        };
        let together = if self.whole { count } else { 1 };
        let laid = (frame.laid(size, together, blocks)).map_err(refused)?;
        let (h, w) = laid.still;
        let frames = clip.frames(&at, w, h, self.filter).map_err(refused)?;
        let frames = laid.set(frames).map_err(refused)?;
        let parts = self.written(&self.times(&at, rate), images.len());
        let mut from = 0;
        for (i, group) in (0u32..).zip(at.chunks(self.together as usize)) {
            let count = group.len() as u32;
            images.push(Still::Frames(Rc::new(Group {
                frames: part(&frames, from, count).map_err(refused)?,
                span: self.span.clone(),
                time: i % self.run,
            })));
            from += count;
        }
        Ok((parts, clip.has_sound()))
    }
}

/// What one of several videos has of the frames and pixels they share.
struct Share {
    at: Vec<u32>,
    pixels: u64,
}

/// Each of several videos' part of `most` frames: one, and of the rest by
/// its `seconds`, what is left over to the largest fractions, the first of
/// two alike.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn parted(most: u32, seconds: &[f64]) -> Vec<u32> {
    let count = seconds.len() as u32;
    let rest = most.saturating_sub(count);
    let total: f64 = seconds.iter().sum();
    let share = |s: &f64| match total > 0.0 {
        true => f64::from(rest) * (s / total),
        false => f64::from(rest) / f64::from(count),
    };
    let raw: Vec<f64> = seconds.iter().map(share).collect();
    let mut parts: Vec<u32> = raw.iter().map(|x| 1 + x.floor() as u32).collect();
    let left = (most.max(count) - parts.iter().sum::<u32>()) as usize;
    let mut order: Vec<usize> = (0..raw.len()).collect();
    order.sort_by(|&a, &b| raw[b].fract().total_cmp(&raw[a].fract()));
    order.iter().take(left).for_each(|&i| parts[i] += 1);
    parts
}

impl Eye {
    /// What each video of `messages` has, where they share.
    fn shares(&self, messages: &[Message]) -> Result<Vec<Share>, String> {
        let refused = |why: String| format!("video: {why}");
        let mut clips = Vec::new();
        for video in messages.iter().flat_map(|m| &m.videos) {
            let blob = inferlet::frames::Blob::from_bytes(&video.bytes, "");
            let clip = media::Clip::open(&blob).map_err(refused)?;
            let rate = Some(clip.fps())
                .filter(|&fps| fps > 0.0)
                .unwrap_or(UNSTATED);
            let area = u64::from(clip.height()) * u64::from(clip.width());
            clips.push((video.pace, clip.count(), rate, area));
        }
        let (Sampled::Spread { most, .. }, Frame::Smart { max_pixels, .. }) =
            (self.sampled, &self.frame)
        else {
            return Err("the model's `meta.video` shares no frames of this rule".into());
        };
        let seconds: Vec<f64> = (clips.iter().map(|c| f64::from(c.1) / c.2)).collect();
        let read: Vec<(Vec<u32>, u64)> = (clips.iter().zip(parted(most, &seconds)))
            .map(|(&(pace, total, rate, area), own)| {
                let mut sampled = self.sampled.asked(pace, total, rate);
                if let Sampled::Spread { most, .. } = &mut sampled {
                    *most = own.min(*most);
                }
                let at = sampled.of(total, rate, self.together);
                let volume = at.len() as u64 * area;
                (at, volume)
            })
            .collect();
        let total: u64 = read.iter().map(|(_, volume)| volume).sum();
        let share = |(at, volume)| Share {
            at,
            pixels: crate::vision::shared(*max_pixels, volume, total),
        };
        Ok(read.into_iter().map(share).collect())
    }
}

/// `count` of `frames` from `from`.
fn part(frames: &media::Frames, from: u32, count: u32) -> Result<media::Frames, String> {
    if count == 1 {
        return frames.frame(from);
    }
    let each = (from..from + count).map(|i| frames.frame(i));
    let each = each.collect::<Result<Vec<_>, _>>()?;
    media::Frames::concat(&each.iter().collect::<Vec<_>>())
}

/// Every video of `messages` in place of its part, as `eye` reads it, and
/// whether any holds sound, which is not heard.
///
/// # Errors
///
/// A video that is no clip, or one the model does not read.
pub fn seen(messages: &mut [Message], eye: &Eye) -> Result<bool, String> {
    let mut sound = false;
    let several = messages.iter().map(|m| m.videos.len()).sum::<usize>() > 1;
    let mut shares = match eye.budget && several {
        true => eye.shares(messages)?,
        false => Vec::new(),
    }
    .into_iter();
    for m in messages.iter_mut().filter(|m| !m.videos.is_empty()) {
        let videos = std::mem::take(&mut m.videos);
        let mut parts = Vec::new();
        for part in std::mem::take(&mut m.parts) {
            match part {
                Part::Video(i) => {
                    let (read, sounds) =
                        eye.read(&videos[i], shares.next().as_ref(), &mut m.images)?;
                    parts.extend(read);
                    sound |= sounds;
                }
                part => parts.push(part),
            }
        }
        m.parts = parts;
    }
    Ok(sound)
}

#[cfg(test)]
mod tests;
