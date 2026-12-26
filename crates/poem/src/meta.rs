//! What a program publishes of its model to its guests
//! (`program(..., meta = {...})`), as one JSON object the host passes on
//! unread, but for [`CONTEXT`], the context the model serves, and
//! [`FIRE_ROWS`], the rows of one fire, which size its budgets.

/// The top-level key of a model's meta naming the context it serves, in
/// tokens, where its checkpoint's config would read as another.
pub const CONTEXT: &str = "context";

/// The top-level key of a model's meta naming the rows of the largest fire
/// its guests cannot cut, where that is past its context: a memory as long as
/// the context beside the decoder's tokens.
pub const FIRE_ROWS: &str = "fire_rows";

/// The top-level key of a model's meta naming how often a conversation with
/// it is served, in milliseconds: a fire of it each `period_ms`, late past
/// that.
pub const PERIOD: &str = "period_ms";

/// The period `meta` (a model's meta, as JSON) states ([`PERIOD`]), in
/// microseconds, where it states one.
#[must_use]
pub fn period_us(meta: &str) -> Option<u32> {
    let ms = serde_json::from_str::<serde_json::Value>(meta)
        .ok()?
        .get(PERIOD)?
        .as_f64()
        .filter(|ms| *ms > 0.0)?;
    Some((ms * 1e3).round() as u32)
}

/// The context `meta` (a model's meta, as JSON) states ([`CONTEXT`]), where
/// it states one.
#[must_use]
pub fn context(meta: &str) -> Option<i64> {
    stated(meta, CONTEXT)
}

/// The rows of one fire `meta` states ([`FIRE_ROWS`]), where it states them.
#[must_use]
pub fn fire_rows(meta: &str) -> Option<u32> {
    u32::try_from(stated(meta, FIRE_ROWS)?).ok()
}

/// The token rows `meta` (a model's meta, as JSON) has a denoiser read of
/// a still or a clip in one pass, where its `latent` states either (a still
/// at `temporal_compression` 1, a clip where it compresses space and time
/// both) and a default size (`sampling.size`).
///
/// A still's: its default picture's, and the widest of that, the largest it
/// is made for (`made_for.pixels`, where it states one beside the `largest`
/// it refuses past; else `largest.pixels`) and its default with one reference
/// at its most (`reference.max_pixels`, or `reference.short_edge.max` squared
/// where only that bounds it). A clip's, where it states its default's length
/// (`sampling.frames`): the shortest such a clip is cut to at that size
/// (`sampling.least_frames`, else its first frames alone), and the default. A
/// clip naming no length is cut to the frames a load seats, so its shortest
/// is what a load must hold and its default what it holds where it can.
///
/// A frame's tokens are its pixels over a token's: `spatial_compression`
/// squared a latent, times `patch`, the latents of a token the program's token
/// grid cuts (a DiT's 2x2, a UNet's one); where it states no grid, its side's
/// `size_multiple` squared. As many each latent frame ([`latent_frames`]),
/// beside a clip's streams ([`stream_rows`]) and its text: its `max_tokens`
/// where a number, in each of the `streams` that read it (by default one), one
/// row where it states no bound (a picture never comes without a prompt), else
/// its conditions' rows ([`condition_rows`]). What a load must hold is one
/// lane's rows, which no guest cuts; a still's most, as many lanes as its
/// picture's input states one pass carries (a guided pair a UNet denoises
/// together, which a guest may yet fire apart).
#[must_use]
pub fn latent_rows(meta: &str, patch: Option<u64>, lanes: u32) -> Option<LatentRows> {
    use serde_json::Value;
    let meta = serde_json::from_str::<Value>(meta).ok()?;
    let latent = meta.get("latent")?;
    let compression = |key| latent.get(key).and_then(Value::as_u64);
    let clip = match compression("temporal_compression")? {
        1 => false,
        _ if compression("spatial_compression")? > 1 => true,
        _ => return None,
    };
    // (a token's pixels: its latents', `spatial_compression` squared each,
    // where the program's token grid states its patch; else its side's
    // `size_multiple` squared)
    let side = |key| compression(key).filter(|&m| m > 0);
    let token = match (side("spatial_compression"), patch.filter(|&p| p > 0)) {
        (Some(sc), Some(patch)) => sc * sc * patch,
        _ => {
            let multiple = side("size_multiple").or_else(|| side("spatial_compression"))?;
            multiple * multiple
        }
    };
    // (and the latents of a token)
    let voxels = side("spatial_compression").map_or(1, |sc| (token / (sc * sc)).max(1));
    let tokens = |pixels: u64| pixels / token;
    let of_text = |key| meta.get("text").and_then(|text| text.get(key));
    let text = match of_text("max_tokens") {
        Some(bound) => {
            let streams = of_text("streams").and_then(Value::as_u64);
            bound.as_u64().unwrap_or(1) * streams.unwrap_or(1)
        }
        None => condition_rows(&meta),
    };
    let sampling = meta.get("sampling")?;
    let size = sampling.get("size")?;
    let side = |key| size.get(key).and_then(Value::as_u64);
    let drawn = side("width")? * side("height")?;
    let laid = |rows: u64| u32::try_from(rows + text).ok();
    let fire = |patches: u64, streams: u64| {
        Some(poem_ir::DefaultFire {
            lanes: guided_lanes(&meta),
            patches: u32::try_from(patches).ok()?,
            voxels: u32::try_from(patches * voxels).ok()?,
            text: u32::try_from(text).ok()?,
            streams: u32::try_from(streams).ok()?,
        })
    };
    if clip {
        let of =
            |frames| tokens(drawn) * latent_frames(latent, frames) + stream_rows(latent, frames);
        let shortest = (sampling.get("least_frames"))
            .or_else(|| latent.get("first_frames"))
            .and_then(Value::as_u64);
        let (least, most) = (shortest.unwrap_or(1), sampling.get("frames")?.as_u64()?);
        let period = ["frame_period", "temporal_compression"]
            .iter()
            .find_map(|key| compression(key).filter(|&n| n > 0))?;
        let lengths = (least..most).step_by(usize::try_from(period).ok()?);
        let cuts: Option<Vec<u32>> = lengths.chain([most]).map(|n| laid(of(n))).collect();
        return Some(LatentRows {
            default: laid(of(least))?,
            most: laid(of(most))?,
            cuts: cuts?,
            fire: fire(
                tokens(drawn) * latent_frames(latent, most),
                stream_rows(latent, most),
            )?,
        });
    }
    let default = tokens(drawn);
    let pixels = |at: &Value| {
        at.get("pixels")
            .or_else(|| at.get("max_pixels"))
            .and_then(Value::as_u64)
    };
    // (the largest a release is made for, where it states one beside the
    // largest it refuses past)
    let largest = (meta.get("made_for").filter(|made| !made.is_null()))
        .or_else(|| meta.get("largest"))
        .and_then(pixels)
        .map(tokens);
    // (a reference bounded by its short side alone: the square of it)
    let square = |at: &Value| {
        let side = at.get("short_edge")?.get("max")?.as_u64()?;
        side.checked_mul(side)
    };
    let reference = (meta.get("reference"))
        .and_then(|at| pixels(at).or_else(|| square(at)))
        .map(|p| default + tokens(p));
    let most = [Some(default), largest, reference]
        .into_iter()
        .flatten()
        .max()?;
    Some(LatentRows {
        default: laid(default)?,
        most: laid(most)?.checked_mul(lanes.max(1))?,
        cuts: Vec::new(),
        fire: fire(default, 0)?,
    })
}

/// The latent frames of a clip of `frames` frames, as the latent guest lays
/// them: `first_latents` of its first `first_frames`, then `latent_period`
/// more each `frame_period` frames begun past them (by default one, then one
/// each `temporal_compression`).
fn latent_frames(latent: &serde_json::Value, frames: u64) -> u64 {
    let at = |key: &str, default: u64| {
        (latent.get(key).and_then(serde_json::Value::as_u64))
            .filter(|&n| n > 0)
            .unwrap_or(default)
    };
    let period = at("frame_period", at("temporal_compression", 1));
    let periods = frames
        .saturating_sub(at("first_frames", 1))
        .div_ceil(period);
    at("first_latents", 1) + periods * at("latent_period", 1)
}

/// The rows of the streams beside a clip of `frames` frames (its sound):
/// each `stream_rates` rows a second of it a channel (`stream_channels`), at
/// the `fps` it plays at; none where it states no `fps`.
fn stream_rows(latent: &serde_json::Value, frames: u64) -> u64 {
    use serde_json::Value;
    let (Some(rates), Some(fps)) = (
        latent.get("stream_rates").and_then(Value::as_object),
        latent.get("fps").and_then(Value::as_f64),
    ) else {
        return 0;
    };
    (rates.iter())
        .filter_map(|(stream, rate)| {
            let channels = (latent.get("stream_channels"))
                .and_then(|of| of.get(stream))
                .and_then(Value::as_u64)
                .unwrap_or(1);
            let rows = frames as f64 / fps * rate.as_f64()?;
            Some(channels * rows.round_ties_even() as u64)
        })
        .sum()
}

/// The rows a prompt's conditions (`conditions`, as the latent guest reads
/// them) lay beside a picture in its pass: each condition read a row a
/// token (an encoding of `rows` "all"), a block's rows its widest such
/// encoding's `tokens` (a block's encodings lie side by side), its blocks'
/// one after another. A condition pooled to its last row (every encoding of
/// `rows` "end") is a lane's input, no row of the pass.
fn condition_rows(meta: &serde_json::Value) -> u64 {
    use serde_json::Value;
    let Some(conditions) = meta.get("conditions").and_then(Value::as_array) else {
        return 0;
    };
    let rows_all = |e: &Value| {
        e.get("rows")
            .and_then(Value::as_str)
            .is_none_or(|rows| rows == "all")
    };
    conditions
        .iter()
        .filter_map(|c| c.get("blocks")?.as_array())
        .flatten()
        .filter_map(Value::as_array)
        .map(|block| {
            block
                .iter()
                .filter(|e| rows_all(e))
                .filter_map(|e| e.get("tokens")?.as_u64())
                .max()
                .unwrap_or(0)
        })
        .sum()
}

/// A still's or a clip's rows in one pass ([`latent_rows`]): of the one a
/// load must hold, and of the widest it holds where it can.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatentRows {
    pub default: u32,
    pub most: u32,
    /// A clip's at every length between the two, ascending.
    pub cuts: Vec<u32>,
    /// What the default size fires together, a clip's at its default frames.
    pub fire: poem_ir::DefaultFire,
}

/// The lanes a request naming no guidance fires beside one another: two
/// where its driver sends a negative with the prompt, else one. A latent
/// space guided free of a classifier (`latent.guidance` `cfg`) does past a
/// guidance of 1, any expert's (`sampling.guidance`, a number or one an
/// expert); one whose denoiser reads the guidance (`embedded`), or that
/// samples without, does not. A flow stating its `sampling.form` does at any
/// weight but its form's none: 0 for `push` and `blend`, 1 for
/// `from_uncond`.
fn guided_lanes(meta: &serde_json::Value) -> u32 {
    use serde_json::Value;
    let any = |guided: &dyn Fn(f64) -> bool| match meta.pointer("/sampling/guidance") {
        Some(Value::Array(each)) => each.iter().filter_map(Value::as_f64).any(guided),
        Some(at) => at.as_f64().is_some_and(guided),
        None => false,
    };
    let text = |at: &str| meta.pointer(at).and_then(Value::as_str);
    let pair = match (text("/latent/guidance"), text("/sampling/form")) {
        (Some("cfg"), _) => any(&|guidance| guidance > 1.0),
        (_, Some("push" | "blend")) => any(&|guidance| guidance != 0.0),
        (_, Some("from_uncond")) => any(&|guidance| guidance != 1.0),
        _ => false,
    };
    1 + u32::from(pair)
}

fn stated(meta: &str, key: &str) -> Option<i64> {
    serde_json::from_str::<serde_json::Value>(meta)
        .ok()?
        .get(key)?
        .as_i64()
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_still_is_its_widest_pass_in_tokens_beside_its_text() {
        let meta = |extra: &str| {
            format!(
                r#"{{"latent": {{"spatial_compression": 8, "size_multiple": 16, "temporal_compression": 1}},
                "text": {{"max_tokens": 512}}, "sampling": {{"size": {{"width": 1024, "height": 1024}}}}{extra}}}"#
            )
        };
        let still = |default: u32, most: u32| Some((default, most));
        // (a lane of it at its default size is its default pass)
        let latent_rows = |meta: &str, patch, lanes| {
            let rows = super::latent_rows(meta, patch, lanes)?;
            assert_eq!(rows.fire.lane(), rows.default);
            Some((rows.default, rows.most))
        };
        assert_eq!(latent_rows(&meta(""), None, 1), still(4608, 4608));
        assert_eq!(
            latent_rows(&meta(r#", "largest": {"pixels": 4194304}"#), None, 1),
            still(4608, 16384 + 512)
        );
        assert_eq!(
            latent_rows(&meta(r#", "reference": {"max_pixels": 1048576}"#), None, 1),
            still(4608, 4096 + 4096 + 512)
        );
        let video = r#"{"latent": {"size_multiple": 16, "temporal_compression": 4}, "sampling": {"size": {"width": 1024, "height": 1024}}}"#;
        assert_eq!(latent_rows(video, None, 1), None);
        assert_eq!(latent_rows("{}", None, 1), None);
        // SD 3.5's: CLIP-L and CLIP-G side by side (77 rows), then T5's
        // 256; the pooled CLIPs a lane's input
        let joint = r#"{"latent": {"size_multiple": 16, "temporal_compression": 1},
            "sampling": {"size": {"width": 1024, "height": 1024}},
            "conditions": [
                {"input": "context", "blocks": [[{"tokens": 77, "rows": "all"}, {"tokens": 77, "rows": "all"}], [{"tokens": 256}]]},
                {"input": "pooled", "blocks": [[{"tokens": 77, "rows": "end"}, {"tokens": 77, "rows": "end"}]]}]}"#;
        assert_eq!(latent_rows(joint, None, 1), still(4096 + 333, 4096 + 333));
        // A UNet's tokens are its latents (a patch of one), whatever side its
        // downsampling asks of a picture: SD 1.5's 512² beside CLIP's 77
        let unet = r#"{"latent": {"spatial_compression": 8, "size_multiple": 64, "temporal_compression": 1},
            "sampling": {"size": {"width": 512, "height": 512}},
            "conditions": [{"input": "context", "blocks": [[{"tokens": 77}]]}]}"#;
        assert_eq!(latent_rows(unet, Some(1), 1), still(4096 + 77, 4096 + 77));
        // (its guided pair one pass at its most, one lane its default)
        assert_eq!(
            latent_rows(unet, Some(1), 2),
            still(4096 + 77, 2 * (4096 + 77))
        );
        // The largest a release is made for, beside the largest it refuses
        // past
        assert_eq!(
            latent_rows(
                &meta(r#", "largest": {"pixels": 37748736}, "made_for": {"pixels": 2097152}"#),
                None,
                1
            ),
            still(4608, 8192 + 512)
        );
        // and a DiT's patch of 2x2 latents
        assert_eq!(latent_rows(&meta(""), Some(4), 1), still(4608, 4608));
        // (a text of no stated bound: one row, past the picture's alone)
        let unbounded = r#"{"latent": {"size_multiple": 16, "temporal_compression": 1},
            "text": {"max_tokens": "none"}, "sampling": {"size": {"width": 1024, "height": 1024}}}"#;
        assert_eq!(latent_rows(unbounded, None, 1), still(4097, 4097));
        // (no default size: no pass a fire top must hold is stated)
        let sizeless = r#"{"latent": {"size_multiple": 16, "temporal_compression": 1}, "largest": {"pixels": 1048576}}"#;
        assert_eq!(latent_rows(sizeless, None, 1), None);
    }

    /// A guided request is a pair of lanes; one its denoiser reads the
    /// guidance of, or sampled at 1, is one.
    #[test]
    fn a_guided_default_fires_its_pair() {
        let lanes = |form: &str, sampled: &str| {
            let meta = format!(
                r#"{{"latent": {{"spatial_compression": 8, "temporal_compression": 1, "guidance": "{form}"}},
                "sampling": {{"size": {{"width": 1024, "height": 1024}}, "guidance": {sampled}}},
                "conditions": [{{"input": "context", "blocks": [[{{"tokens": 77}}]]}}]}}"#
            );
            let fire = super::latent_rows(&meta, Some(4), 1).expect("a still").fire;
            (fire.lanes, fire.lane(), fire.voxels)
        };
        // 1024² at a patch of 2x2 latents, beside CLIP's 77
        assert_eq!(lanes("cfg", "5.0"), (2, 4096 + 77, 16_384));
        assert_eq!(lanes("cfg", "[1.0, 3.0]").0, 2);
        assert_eq!(lanes("cfg", "1.0").0, 1);
        assert_eq!(lanes("embedded", "6.0").0, 1);
        let form = |form: &str, guidance: f64| {
            super::guided_lanes(&serde_json::json!({
                "sampling": {"form": form, "guidance": guidance}
            }))
        };
        assert_eq!((form("push", 2.0), form("push", 0.0)), (2, 1));
        assert_eq!((form("from_uncond", 2.0), form("from_uncond", 1.0)), (2, 1));
    }

    #[test]
    fn a_clip_is_its_latent_frames_beside_its_sound_and_its_text() {
        let clip = |grid: &str, sampling: &str| {
            format!(
                r#"{{"latent": {{"spatial_compression": 16, "size_multiple": 32, {grid}}},
                "text": {{"max_tokens": 100}}, "largest": {{"pixels": 1048576, "frames": 345}},
                "sampling": {{"size": {{"width": 832, "height": 480}}{sampling}}}}}"#
            )
        };
        let rows = |default, most| Some((default, most));
        let latent_rows = |meta: &str, patch, lanes| {
            // (a lane of it at its default frames is its most)
            super::latent_rows(meta, patch, lanes).map(|rows| {
                assert_eq!(rows.fire.lane(), rows.most);
                (rows.default, rows.most)
            })
        };
        // (its shortest clip held, its default its most, whatever its largest)
        let every_fourth = r#""temporal_compression": 4, "first_frames": 1"#;
        assert_eq!(
            latent_rows(&clip(every_fourth, r#", "frames": 81"#), None, 1),
            rows(390 + 100, 390 * 21 + 100)
        );
        // MiniMax-H3's grid, 17n + 5 frames to 5n + 2, and its sound's two
        // tracks at 40 rows a second
        let by_periods = r#""temporal_compression": 4, "first_frames": 5, "first_latents": 2,
            "frame_period": 17, "latent_period": 5, "fps": 24,
            "stream_rates": {"audio": 40}, "stream_channels": {"audio": 2}"#;
        assert_eq!(
            latent_rows(
                &clip(by_periods, r#", "frames": 124, "least_frames": 22"#),
                None,
                1
            ),
            rows(390 * 7 + 2 * 37 + 100, 390 * 37 + 2 * 207 + 100)
        );
        // its every length between, on its own grid
        let cuts = super::latent_rows(
            &clip(by_periods, r#", "frames": 73, "least_frames": 22"#),
            None,
            1,
        );
        assert_eq!(
            cuts.expect("a clip").cuts,
            [(7, 37), (12, 65), (17, 93), (22, 122)].map(|(l, sound)| 390 * l + 2 * sound + 100)
        );
        // (a prompt two streams read lies in the pass twice)
        let twice = clip(every_fourth, r#", "frames": 81"#)
            .replace(r#""max_tokens": 100"#, r#""max_tokens": 100, "streams": 2"#);
        assert_eq!(
            latent_rows(&twice, None, 1),
            rows(390 + 200, 390 * 21 + 200)
        );
        // (no default length: no pass is stated; nor a sound's, which
        // compresses time alone)
        assert_eq!(latent_rows(&clip(every_fourth, ""), None, 1), None);
        let sound = r#"{"latent": {"spatial_compression": 1, "temporal_compression": 2048},
            "sampling": {"size": {"width": 832, "height": 480}, "frames": 17}}"#;
        assert_eq!(latent_rows(sound, None, 1), None);
    }

    #[test]
    fn a_period_is_read_in_microseconds_or_is_none() {
        assert_eq!(
            super::period_us(r#"{"period_ms": 133.33333}"#),
            Some(133_333)
        );
        for none in ["{}", r#"{"period_ms": 0}"#, "not json"] {
            assert_eq!(super::period_us(none), None);
        }
    }
}
