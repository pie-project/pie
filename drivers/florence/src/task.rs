//! Florence-2's processor, as released (`processing_florence2.py`): a task
//! token's prompt, the tokens it adds past BART's vocabulary, the ban on a
//! repeated trigram the release generates under, and each task's answer
//! read from what the model wrote.

use serde_json::{Value, json};

/// The trigram the release's generation config bans repeating
/// (`no_repeat_ngram_size`).
pub const NO_REPEAT: usize = 3;

/// The bins a box's coordinates are quantized into, along each side.
const BINS: f64 = 1000.0;

/// What a task's answer is read as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    /// The text, its `<s>` and `</s>` dropped.
    Text,
    /// Phrases each followed by boxes: `{"bboxes": [...], "labels": [...]}`.
    Boxes,
    /// Boxes under no phrase, their labels empty.
    Proposals,
    /// Lines of text each followed by its four corners: `{"quad_boxes":
    /// [[x0, y0, ..., x3, y3], ...], "labels": [...]}`.
    Lines,
    /// Outlines, an instance's list of polygons each `[x0, y0, x1, y1, ...]`:
    /// `{"polygons": [[[...], ...], ...], "labels": [...]}`, the labels empty.
    Polygons,
}

/// The tasks a prompt that is a task token alone names: the token, the
/// prompt the processor puts in its place, and how its answer is read.
const TASKS: &[(&str, &str, Answer)] = &[
    ("<OCR>", "What is the text in the image?", Answer::Text),
    (
        "<OCR_WITH_REGION>",
        "What is the text in the image, with regions?",
        Answer::Lines,
    ),
    ("<CAPTION>", "What does the image describe?", Answer::Text),
    (
        "<DETAILED_CAPTION>",
        "Describe in detail what is shown in the image.",
        Answer::Text,
    ),
    (
        "<MORE_DETAILED_CAPTION>",
        "Describe with a paragraph what is shown in the image.",
        Answer::Text,
    ),
    (
        "<OD>",
        "Locate the objects with category name in the image.",
        Answer::Boxes,
    ),
    (
        "<DENSE_REGION_CAPTION>",
        "Locate the objects in the image, with their descriptions.",
        Answer::Boxes,
    ),
    (
        "<REGION_PROPOSAL>",
        "Locate the region proposals in the image.",
        Answer::Proposals,
    ),
];

/// The tasks a task token followed by its input names: the token, the
/// prompt with `{input}` in the input's place, and how its answer is read.
const TASKS_WITH_INPUT: &[(&str, &str, Answer)] = &[
    (
        "<CAPTION_TO_PHRASE_GROUNDING>",
        "Locate the phrases in the caption: {input}",
        Answer::Boxes,
    ),
    (
        "<REFERRING_EXPRESSION_SEGMENTATION>",
        "Locate {input} in the image with mask",
        Answer::Polygons,
    ),
    (
        "<REGION_TO_SEGMENTATION>",
        "What is the polygon mask of region {input}",
        Answer::Polygons,
    ),
    (
        "<OPEN_VOCABULARY_DETECTION>",
        "Locate {input} in the image.",
        Answer::Boxes,
    ),
    (
        "<REGION_TO_CATEGORY>",
        "What is the region {input}?",
        Answer::Text,
    ),
    (
        "<REGION_TO_DESCRIPTION>",
        "What does the region {input} describe?",
        Answer::Text,
    ),
    (
        "<REGION_TO_OCR>",
        "What text is in the region {input}?",
        Answer::Text,
    ),
];

/// A request's text as the processor reads it: the prompt the encoder
/// reads and how the answer is read. A text that names no task is read as
/// it is, its answer the text.
pub fn prompt(text: &str) -> (String, Answer) {
    let text = text.trim();
    for &(token, prompt, answer) in TASKS {
        if text == token {
            return (prompt.to_string(), answer);
        }
    }
    for &(token, prompt, answer) in TASKS_WITH_INPUT {
        if let Some(input) = text.strip_prefix(token) {
            return (prompt.replace("{input}", input), answer);
        }
    }
    (text.to_string(), Answer::Text)
}

/// The tokens the processor adds past BART's vocabulary, in their order: these,
/// a location a bin (`<loc_0>` on), then [`AFTER`].
const BEFORE: [&str; 4] = ["<od>", "</od>", "<ocr>", "</ocr>"];
const LOCATIONS: usize = BINS as usize;
const AFTER: [&str; 20] = [
    "<cap>",
    "</cap>",
    "<ncap>",
    "</ncap>",
    "<dcap>",
    "</dcap>",
    "<grounding>",
    "</grounding>",
    "<seg>",
    "</seg>",
    "<sep>",
    "<region_cap>",
    "</region_cap>",
    "<region_to_desciption>",
    "</region_to_desciption>",
    "<proposal>",
    "</proposal>",
    "<poly>",
    "</poly>",
    "<and>",
];

/// The processor's added token of id `id`, the first of them (`<od>`)
/// `from`, as it spells it; `None` outside them.
pub fn added(id: u32, from: u32) -> Option<String> {
    let at = id.checked_sub(from)? as usize;
    let locations = BEFORE.len()..BEFORE.len() + LOCATIONS;
    if locations.contains(&at) {
        return Some(format!("<loc_{}>", at - locations.start));
    }
    let named = match at.checked_sub(locations.end) {
        Some(at) => AFTER.get(at),
        None => BEFORE.get(at),
    };
    named.map(|name| (*name).to_string())
}

/// The id of the added token `name` spells, [`added`]'s other way.
fn added_id(name: &str, from: u32) -> Option<u32> {
    let place = |names: &[&str]| names.iter().position(|held| *held == name);
    let at = match location(name) {
        Some((bin, "")) if (bin as usize) < LOCATIONS => BEFORE.len() + bin as usize,
        _ => place(&BEFORE).or_else(|| Some(BEFORE.len() + LOCATIONS + place(&AFTER)?))?,
    };
    Some(from + at as u32)
}

/// The bin of the location `text` opens with, and what follows it.
fn location(text: &str) -> Option<(u32, &str)> {
    let (bin, rest) = text.strip_prefix("<loc_")?.split_once('>')?;
    Some((bin.parse().ok()?, rest))
}

/// `text` as the processor's tokenizer reads it: each added token it spells
/// (a region's `<loc_N>`, the first of them `from`) that one token, the text
/// between them as `encode` reads it.
pub fn ids(text: &str, from: u32, encode: impl Fn(&str) -> Vec<u32>) -> Vec<u32> {
    let mut out = Vec::new();
    let (mut start, mut at) = (0, 0);
    while let Some(open) = text[at..].find('<').map(|n| at + n) {
        let close = text[open..].find('>').map(|n| open + n + 1);
        match close.and_then(|end| Some((end, added_id(&text[open..end], from)?))) {
            Some((end, id)) => {
                if start < open {
                    out.extend(encode(&text[start..open]));
                }
                out.push(id);
                (start, at) = (end, end);
            }
            None => at = open + 1,
        }
    }
    if start < text.len() {
        out.extend(encode(&text[start..]));
    }
    out
}

/// `ids` spelled: each run of BART's tokens as `decode` spells it, each
/// added token (the first of them `from`) as the processor does, special
/// tokens kept.
pub fn spelled(ids: &[u32], from: u32, decode: impl Fn(&[u32]) -> String) -> String {
    let mut out = String::new();
    let mut run: Vec<u32> = Vec::new();
    for &id in ids {
        match added(id, from) {
            Some(name) => {
                if !run.is_empty() {
                    out.push_str(&decode(&run));
                    run.clear();
                }
                out.push_str(&name);
            }
            None => run.push(id),
        }
    }
    if !run.is_empty() {
        out.push_str(&decode(&run));
    }
    out
}

/// The tokens a step may not write: each that would repeat a trigram of
/// `ids` (the decoder's tokens so far, its start among them).
pub fn banned(ids: &[u32]) -> Vec<u32> {
    let n = NO_REPEAT;
    if ids.len() + 1 < n {
        return Vec::new();
    }
    let tail = &ids[ids.len() + 1 - n..];
    ids.windows(n)
        .filter(|w| w[..n - 1] == *tail)
        .map(|w| w[n - 1])
        .collect()
}

/// The answer to a task read as `answer` from the decoder's text `text`,
/// its boxes on a picture `width` by `height` pixels.
pub fn answer(text: &str, answer: Answer, width: u32, height: u32) -> Value {
    match answer {
        Answer::Text => Value::String(text.replace("<s>", "").replace("</s>", "")),
        Answer::Boxes => boxes(text, width, height, false),
        Answer::Proposals => boxes(text, width, height, true),
        Answer::Lines => lines(text, width, height),
        Answer::Polygons => polygons(text, width, height),
    }
}

/// `text` without the tokens a text is wrapped in.
fn unwrapped(text: &str) -> String {
    ["<s>", "</s>", "<pad>"]
        .iter()
        .fold(text.to_string(), |text, mark| text.replace(mark, ""))
}

/// Pairs of bins `(x, y)` as the points they stand for on a picture `width`
/// by `height` pixels, each its bin's center, one after another.
fn points(bins: &[u32], width: u32, height: u32) -> Vec<f64> {
    let sides = [f64::from(width) / BINS, f64::from(height) / BINS];
    (bins.iter().enumerate())
        .map(|(i, &bin)| (f64::from(bin) + 0.5) * sides[i % 2])
        .collect()
}

/// The locations `text` opens with, and what follows them.
fn locations(text: &str) -> (Vec<u32>, &str) {
    let (mut bins, mut rest) = (Vec::new(), text);
    while let Some((bin, after)) = location(rest) {
        bins.push(bin);
        rest = after;
    }
    (bins, rest)
}

/// The processor's `ocr`: each run of text on one line that eight locations
/// follow, its label the text and its box those four corners. (The release
/// leaves the decoder's opening `</s>` on the first label.)
fn lines(text: &str, width: u32, height: u32) -> Value {
    let text = unwrapped(text);
    let (mut boxes, mut labels) = (Vec::new(), Vec::new());
    let (mut start, mut at) = (0, 0);
    while let Some(c) = text[at..].chars().next() {
        let (bins, rest) = locations(&text[at..]);
        if at > start && bins.len() >= 8 {
            boxes.push(json!(points(&bins[..8], width, height)));
            labels.push(json!(text[start..at]));
            // Past the eight: a location more opens the next line's text.
            let past = |n: usize| text[at..].match_indices('>').nth(n).map(|(i, _)| i + 1);
            at += past(7).unwrap_or(text.len() - rest.len() - at);
            start = at;
            continue;
        }
        at += c.len_utf8();
        if c == '\n' {
            start = at;
        }
    }
    json!({ "quad_boxes": boxes, "labels": labels })
}

/// The processor's `polygons`: in each run of at least four locations and
/// polygon marks, an instance for each `<poly>...</poly>` (the whole run,
/// where it marks none), whose polygons `<sep>` parts; a last location with
/// no pair is dropped.
fn polygons(text: &str, width: u32, height: u32) -> Value {
    let (mut outlines, mut labels) = (Vec::new(), Vec::new());
    for run in runs(&unwrapped(text)) {
        let marked = run.contains("<poly>") && run.contains("</poly>");
        let instances: Vec<&str> = if marked {
            run.split("<poly>")
                .skip(1)
                .filter_map(|part| Some(part.split_once("</poly>")?.0))
                .collect()
        } else {
            vec![&run]
        };
        for instance in instances {
            // Locations count that a `<sep>` or the end follows.
            let polygons: Vec<Vec<f64>> = (instance.split("<sep>"))
                .filter_map(|part| {
                    let (bins, rest) = locations(part.trim_start_matches(|c| c != '<'));
                    let bins = &bins[..bins.len() / 2 * 2];
                    (rest.is_empty() && !bins.is_empty()).then(|| points(bins, width, height))
                })
                .collect();
            if !polygons.is_empty() {
                outlines.push(json!(polygons));
                labels.push(json!(""));
            }
        }
    }
    json!({ "polygons": outlines, "labels": labels })
}

/// The runs of at least four locations and polygon marks of `text`, nothing
/// between them.
fn runs(text: &str) -> Vec<String> {
    let mark = |rest: &str| {
        ["<sep>", "<poly>", "</poly>"]
            .into_iter()
            .find(|mark| rest.starts_with(mark))
            .map(str::len)
            .or_else(|| location(rest).map(|(_, after)| rest.len() - after.len()))
    };
    let mut found = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let (mut len, mut marks) = (0, 0);
        while let Some(n) = mark(&rest[len..]) {
            len += n;
            marks += 1;
        }
        if marks >= 4 {
            found.push(rest[..len].to_string());
        }
        // Past the run, or the one character that opens none.
        let one = rest.chars().next().map_or(rest.len(), char::len_utf8);
        rest = &rest[len.max(one)..];
    }
    found
}

/// The processor's `description_with_bboxes`: each phrase of text followed
/// by at least four location tokens, its label the phrase and its boxes each
/// four locations, dequantized to the bins' centers. With `bare` (its
/// `bboxes`) the locations need no phrase, and none is their label.
fn boxes(text: &str, width: u32, height: u32, bare: bool) -> Value {
    let (mut bboxes, mut labels) = (Vec::new(), Vec::new());
    for (phrase, locs) in phrases(&unwrapped(text)) {
        let label = if bare { "" } else { phrase.trim() };
        if phrase.is_empty() && !bare {
            continue;
        }
        for corners in locs.as_chunks::<4>().0 {
            bboxes.push(json!(points(corners, width, height)));
            labels.push(json!(label));
        }
    }
    json!({ "bboxes": bboxes, "labels": labels })
}

/// Each run of at least four `<loc_N>` of `text`, with the phrase right
/// before it: the text back to the tag that ends before it, empty where one
/// ends right there (the processor's `([^<]+(?:<loc_\d+>){4,})`, which
/// passes over a run of no phrase).
fn phrases(text: &str) -> Vec<(String, Vec<u32>)> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        let (locs, after) = locations(&rest[open..]);
        if locs.len() >= 4 {
            found.push((rest[..open].to_string(), locs));
            rest = after;
        } else if locs.is_empty() {
            // A tag that is no location: past it.
            rest = after.split_once('>').map_or("", |(_, r)| r);
        } else {
            rest = after;
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The release's: BART's vocabulary is 50265 tokens.
    const FROM: u32 = 50265;

    #[test]
    fn a_task_token_is_read_as_the_processor_reads_it() {
        assert_eq!(
            prompt("<OCR>"),
            ("What is the text in the image?".into(), Answer::Text)
        );
        assert_eq!(
            prompt("<OD>").1,
            Answer::Boxes,
            "detection is read as boxes"
        );
        assert_eq!(
            prompt("<OPEN_VOCABULARY_DETECTION>a cat").0,
            "Locate a cat in the image."
        );
        assert_eq!(prompt("Hello"), ("Hello".into(), Answer::Text));
    }

    #[test]
    fn the_added_tokens_are_numbered_as_the_processor_adds_them() {
        assert_eq!(added(50264, FROM), None);
        assert_eq!(added(50265, FROM).as_deref(), Some("<od>"));
        assert_eq!(added(50269, FROM).as_deref(), Some("<loc_0>"));
        assert_eq!(added(51268, FROM).as_deref(), Some("<loc_999>"));
        assert_eq!(added(51269, FROM).as_deref(), Some("<cap>"));
        assert_eq!(added(51288, FROM).as_deref(), Some("<and>"));
        assert_eq!(added(51289, FROM), None);
    }

    #[test]
    fn a_region_in_a_prompt_is_its_locations_tokens() {
        let bytes = |t: &str| t.bytes().map(u32::from).collect::<Vec<u32>>();
        assert_eq!(
            ids("a <loc_7><loc_999>?<b>", FROM, bytes),
            [97, 32, FROM + 11, FROM + 1003, 63, 60, 98, 62]
        );
        for id in FROM..FROM + 1024 {
            let name = added(id, FROM).unwrap();
            assert_eq!(ids(&name, FROM, bytes), [id], "{name}");
        }
    }

    #[test]
    fn a_repeated_trigram_is_banned() {
        // ... 5 6 7 ... 5 6 -> 7 would repeat `5 6 7`.
        assert_eq!(banned(&[2, 0, 5, 6, 7, 9, 5, 6]), vec![7]);
        assert!(banned(&[2, 0]).is_empty());
    }

    #[test]
    fn detection_reads_phrases_and_their_boxes() {
        let text = "</s><s>chair<loc_0><loc_10><loc_999><loc_500><loc_1><loc_2><loc_3><loc_4>clock<loc_700><loc_282><loc_721><loc_334></s>";
        let got = answer(text, Answer::Boxes, 1000, 2000);
        assert_eq!(got["labels"], json!(["chair", "chair", "clock"]));
        assert_eq!(got["bboxes"][0], json!([0.5, 21.0, 999.5, 1001.0]));
        assert_eq!(got["bboxes"][2], json!([700.5, 565.0, 721.5, 669.0]));
    }

    #[test]
    fn proposals_are_boxes_under_no_phrase() {
        let text = "</s><s><loc_0><loc_10><loc_999><loc_500><loc_1><loc_2><loc_3><loc_4></s>";
        let got = answer(text, Answer::Proposals, 1000, 2000);
        assert_eq!(got["labels"], json!(["", ""]));
        assert_eq!(got["bboxes"][0], json!([0.5, 21.0, 999.5, 1001.0]));
        assert_eq!(answer(text, Answer::Boxes, 1000, 2000)["labels"], json!([]));
    }

    #[test]
    fn a_line_of_text_is_read_with_its_corners() {
        let corners = |n: u32| (n..n + 8).map(|i| format!("<loc_{i}>")).collect::<String>();
        let text = format!(
            "</s><s>ALL a<b{}2nd{}lost<loc_1></s>",
            corners(0),
            corners(100)
        );
        let got = answer(&text, Answer::Lines, 1000, 2000);
        assert_eq!(got["labels"], json!(["ALL a<b", "2nd"]));
        assert_eq!(
            got["quad_boxes"][0],
            json!([0.5, 3.0, 2.5, 7.0, 4.5, 11.0, 6.5, 15.0])
        );
    }

    #[test]
    fn an_outline_is_read_a_polygon_at_a_time() {
        let read = |text: &str| answer(text, Answer::Polygons, 1000, 1000);
        // One instance of two polygons, the second's last location alone.
        let got =
            read("</s><s><loc_1><loc_2><loc_3><loc_4><loc_5><loc_6><sep><loc_7><loc_8><loc_9></s>");
        assert_eq!(
            got,
            json!({"polygons": [[[1.5, 2.5, 3.5, 4.5, 5.5, 6.5], [7.5, 8.5]]], "labels": [""]})
        );
        let got = read("cat<poly><loc_1><loc_2></poly><poly><loc_3><loc_4></poly>");
        assert_eq!(
            got["polygons"],
            json!([[[1.5, 2.5]], [[3.5, 4.5]]]),
            "an instance a mark"
        );
        assert_eq!(read("<loc_1><loc_2><loc_3>")["polygons"], json!([]));
    }

    #[test]
    fn text_drops_its_ends() {
        assert_eq!(
            answer("</s><s>A cat.</s>", Answer::Text, 1, 1),
            json!("A cat.")
        );
    }
}
