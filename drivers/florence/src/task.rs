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
}

/// The tasks a prompt that is a task token alone names: the token, the
/// prompt the processor puts in its place, and how its answer is read.
const TASKS: &[(&str, &str, Answer)] = &[
    ("<OCR>", "What is the text in the image?", Answer::Text),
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
        Answer::Boxes,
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

/// The processor's added token of id `id`, the first of them (`<od>`)
/// `from`, as it spells it; `None` outside them.
pub fn added(id: u32, from: u32) -> Option<String> {
    const BEFORE: [&str; 4] = ["<od>", "</od>", "<ocr>", "</ocr>"];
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
    let at = id.checked_sub(from)? as usize;
    match at {
        0..4 => Some(BEFORE[at].to_string()),
        4..1004 => Some(format!("<loc_{}>", at - 4)),
        _ => AFTER.get(at - 1004).map(|s| (*s).to_string()),
    }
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
        Answer::Boxes => boxes(text, width, height),
    }
}

/// The processor's `description_with_bboxes`: each phrase of text followed
/// by at least four location tokens, its label the phrase (up to its first
/// tag) and its boxes each four locations, dequantized to the bins'
/// centers.
fn boxes(text: &str, width: u32, height: u32) -> Value {
    let text = text
        .replace("<s>", "")
        .replace("</s>", "")
        .replace("<pad>", "");
    let (w, h) = (f64::from(width) / BINS, f64::from(height) / BINS);
    let mut bboxes: Vec<Value> = Vec::new();
    let mut labels: Vec<Value> = Vec::new();
    for (phrase, locs) in phrases(&text) {
        let label = phrase.trim();
        for q in locs.as_chunks::<4>().0 {
            let at = |i: usize, side: f64| (f64::from(q[i]) + 0.5) * side;
            bboxes.push(json!([at(0, w), at(1, h), at(2, w), at(3, h)]));
            labels.push(Value::String(label.to_string()));
        }
    }
    json!({ "bboxes": bboxes, "labels": labels })
}

/// Each phrase of `text` with the location bins that follow it: a run of
/// text up to `<`, its tags dropped, then at least four `<loc_N>` (the
/// processor's `([^<]+(?:<loc_\d+>){4,})`). A run of text no four
/// locations follow is passed over.
fn phrases(text: &str) -> Vec<(String, Vec<u32>)> {
    let mut found = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else { break };
        let phrase = &rest[..lt];
        let mut after = &rest[lt..];
        let mut locs = Vec::new();
        while let Some(n) = after
            .strip_prefix("<loc_")
            .and_then(|r| r.split_once('>'))
            .and_then(|(n, r)| n.parse::<u32>().ok().map(|n| (n, r)))
        {
            locs.push(n.0);
            after = n.1;
        }
        if !phrase.is_empty() && locs.len() >= 4 {
            found.push((phrase.to_string(), locs));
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
    fn text_drops_its_ends() {
        assert_eq!(
            answer("</s><s>A cat.</s>", Answer::Text, 1, 1),
            json!("A cat.")
        );
    }
}
