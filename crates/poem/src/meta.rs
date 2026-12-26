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
/// a still in one pass, where its `latent` states stills
/// (`temporal_compression` 1) and a default size: its default picture's
/// (`sampling.size`), and the widest of that, the largest it is made for
/// (`made_for.pixels`, where it states one beside the `largest` it refuses
/// past; else `largest.pixels`) and its default with one reference at its
/// most (`reference.max_pixels`, or `reference.short_edge.max` squared
/// where only that bounds it). A picture's tokens are its pixels over a
/// token's: `spatial_compression` squared a latent, times `patch`, the
/// latents of a token the program's token grid cuts (a DiT's 2x2, a UNet's
/// one); where it states no grid, its side's `size_multiple` squared. Each
/// beside its text: its `max_tokens` where a number, one row where it
/// states no bound (a picture never comes without a prompt), else its
/// conditions' rows ([`condition_rows`]). Its default is one lane's rows;
/// its most, as many lanes as its picture's input states one pass carries
/// (a guided pair a UNet denoises together).
#[must_use]
pub fn still_rows(meta: &str, patch: Option<u64>, lanes: u32) -> Option<Still> {
    use serde_json::Value;
    let meta = serde_json::from_str::<Value>(meta).ok()?;
    let latent = meta.get("latent")?;
    if latent.get("temporal_compression").and_then(Value::as_u64) != Some(1) {
        return None;
    }
    // (a token's pixels: its latents', `spatial_compression` squared each,
    // where the program's token grid states its patch; else its side's
    // `size_multiple` squared)
    let side = |key| latent.get(key).and_then(Value::as_u64).filter(|&m| m > 0);
    let token = match (side("spatial_compression"), patch.filter(|&p| p > 0)) {
        (Some(sc), Some(patch)) => sc * sc * patch,
        _ => {
            let multiple = side("size_multiple").or_else(|| side("spatial_compression"))?;
            multiple * multiple
        }
    };
    let tokens = |pixels: u64| pixels / token;
    let text = match meta.get("text").and_then(|text| text.get("max_tokens")) {
        Some(bound) => bound.as_u64().unwrap_or(1),
        None => condition_rows(&meta),
    };
    let size = meta.get("sampling")?.get("size")?;
    let side = |key| size.get(key).and_then(Value::as_u64);
    let default = tokens(side("width")? * side("height")?);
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
    Some(Still {
        default: u32::try_from(default + text).ok()?,
        most: u32::try_from((most + text) * u64::from(lanes.max(1))).ok()?,
    })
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

/// A still's rows in one pass ([`still_rows`]): at the program's default
/// size, and at its most.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Still {
    pub default: u32,
    pub most: u32,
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
        let still = |default, most| Some(super::Still { default, most });
        assert_eq!(super::still_rows(&meta(""), None, 1), still(4608, 4608));
        assert_eq!(
            super::still_rows(&meta(r#", "largest": {"pixels": 4194304}"#), None, 1),
            still(4608, 16384 + 512)
        );
        assert_eq!(
            super::still_rows(&meta(r#", "reference": {"max_pixels": 1048576}"#), None, 1),
            still(4608, 4096 + 4096 + 512)
        );
        let video = r#"{"latent": {"size_multiple": 16, "temporal_compression": 4}, "sampling": {"size": {"width": 1024, "height": 1024}}}"#;
        assert_eq!(super::still_rows(video, None, 1), None);
        assert_eq!(super::still_rows("{}", None, 1), None);
        // SD 3.5's: CLIP-L and CLIP-G side by side (77 rows), then T5's
        // 256; the pooled CLIPs a lane's input
        let joint = r#"{"latent": {"size_multiple": 16, "temporal_compression": 1},
            "sampling": {"size": {"width": 1024, "height": 1024}},
            "conditions": [
                {"input": "context", "blocks": [[{"tokens": 77, "rows": "all"}, {"tokens": 77, "rows": "all"}], [{"tokens": 256}]]},
                {"input": "pooled", "blocks": [[{"tokens": 77, "rows": "end"}, {"tokens": 77, "rows": "end"}]]}]}"#;
        assert_eq!(
            super::still_rows(joint, None, 1),
            still(4096 + 333, 4096 + 333)
        );
        // A UNet's tokens are its latents (a patch of one), whatever side its
        // downsampling asks of a picture: SD 1.5's 512² beside CLIP's 77
        let unet = r#"{"latent": {"spatial_compression": 8, "size_multiple": 64, "temporal_compression": 1},
            "sampling": {"size": {"width": 512, "height": 512}},
            "conditions": [{"input": "context", "blocks": [[{"tokens": 77}]]}]}"#;
        assert_eq!(
            super::still_rows(unet, Some(1), 1),
            still(4096 + 77, 4096 + 77)
        );
        // (its guided pair one pass at its most, one lane its default)
        assert_eq!(
            super::still_rows(unet, Some(1), 2),
            still(4096 + 77, 2 * (4096 + 77))
        );
        // The largest a release is made for, beside the largest it refuses
        // past
        assert_eq!(
            super::still_rows(
                &meta(r#", "largest": {"pixels": 37748736}, "made_for": {"pixels": 2097152}"#),
                None,
                1
            ),
            still(4608, 8192 + 512)
        );
        // and a DiT's patch of 2x2 latents
        assert_eq!(super::still_rows(&meta(""), Some(4), 1), still(4608, 4608));
        // (a text of no stated bound: one row, past the picture's alone)
        let unbounded = r#"{"latent": {"size_multiple": 16, "temporal_compression": 1},
            "text": {"max_tokens": "none"}, "sampling": {"size": {"width": 1024, "height": 1024}}}"#;
        assert_eq!(super::still_rows(unbounded, None, 1), still(4097, 4097));
        // (no default size: no pass a fire top must hold is stated)
        let sizeless = r#"{"latent": {"size_multiple": 16, "temporal_compression": 1}, "largest": {"pixels": 1048576}}"#;
        assert_eq!(super::still_rows(sizeless, None, 1), None);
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
