//! A tokenizer of bytes with ChatML's added tokens: what the ChatML and
//! Qwen 4 tests encode a prompt with, where a marker typed in a request must
//! stay text.

use inferlet::pieces::Mark;

/// The added tokens of a ChatML tokenizer, the ones a prompt is marked with.
pub const ADDED: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
];

/// The id of the first added token, the rest after it in [`ADDED`]'s order.
pub const FIRST: u32 = 1000;
/// A picture's span, as its handle spells it.
pub const PICTURE: u32 = 2000;

/// The id of the added token `literal`, where it is one.
#[must_use]
pub fn id(literal: &str) -> Option<u32> {
    ADDED
        .iter()
        .position(|added| *added == literal)
        .map(|i| FIRST + i as u32)
}

/// A tokenizer of bytes that takes an added token only where the whole of its
/// literal is control, as [`inferlet::pieces::encode_marked`] does.
///
/// # Errors
///
/// None: the signature is the drivers' encoder's.
pub fn encode(run: &[(Mark, &str)]) -> Result<Vec<u32>, String> {
    let text: String = run.iter().map(|(_, text)| *text).collect();
    let control: Vec<bool> = run
        .iter()
        .flat_map(|(mark, text)| std::iter::repeat_n(*mark == Mark::Control, text.len()))
        .collect();
    let mut tokens = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let added = ADDED.iter().position(|literal| {
            text.as_bytes()[at..].starts_with(literal.as_bytes())
                && control[at..at + literal.len()].iter().all(|c| *c)
        });
        if let Some(i) = added {
            tokens.push(FIRST + i as u32);
            at += ADDED[i].len();
        } else {
            tokens.push(text.as_bytes()[at].into());
            at += 1;
        }
    }
    Ok(tokens)
}

/// `tokens` as text, an added token between `[` and `]`.
///
/// # Panics
///
/// Where they are not UTF-8.
#[must_use]
pub fn shown(tokens: &[u32]) -> String {
    let bytes = tokens.iter().flat_map(|&token| match token {
        PICTURE => b"[picture]".to_vec(),
        token if token >= FIRST => format!("[{}]", ADDED[(token - FIRST) as usize]).into_bytes(),
        byte => vec![byte as u8],
    });
    String::from_utf8(bytes.collect()).unwrap()
}
