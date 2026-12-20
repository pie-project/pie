use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::codegen::error::EmitError;

pub const STREAMED_BINDINGS_BUFFER: usize = 13;
// Node words have their own low-byte tags. This word opens a tail of raw IDs.
const BINDINGS: u32 = 0xF5;

pub(super) fn argument() -> String {
    format!("    const device uint* region_refs [[buffer({STREAMED_BINDINGS_BUFFER})]],\n")
}

/// Split the dispatch and node words from the region's binding table.
pub fn split_streamed_bindings(steps: &[u32]) -> (&[u32], &[u32]) {
    match steps.iter().position(|&word| word == BINDINGS) {
        Some(at) => (&steps[..at], &steps[at + 1..]),
        None => (steps, &[]),
    }
}

/// What opens a reference in the emitted source, `MARK` then its kind (`v`,
/// `p`, `n` or `r`) then its id: a control character no MSL text holds, so
/// no template or comment is read as one.
const MARK: char = '\u{1}';

pub(super) fn value_ref(value: u32) -> String {
    format!("{MARK}v{value}")
}

/// Assign slots only after scheduling has discarded unused code. Values and
/// op parameters each have their own first-use order in the uploaded table.
pub(super) fn finish(source: String, mut steps: Vec<u32>) -> Result<(String, Vec<u32>), EmitError> {
    let mut output = String::with_capacity(source.len());
    let (mut values, mut params, mut names) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    let (mut value_ids, mut param_ids) = (Vec::new(), Vec::new());
    let mut rest = source.as_str();
    // v and p read value and parameter slots; n and r name node and value locals.
    while let Some((prefix, marker)) = rest.split_once(MARK) {
        output.push_str(prefix);
        let kind = marker
            .bytes()
            .next()
            .ok_or(EmitError::StreamedReferenceMalformed)?;
        let digits = &marker[1..];
        let count = digits.bytes().take_while(u8::is_ascii_digit).count();
        let id = digits[..count]
            .parse::<u32>()
            .map_err(|_| EmitError::StreamedReferenceMalformed)?;
        rest = &digits[count..];
        match kind {
            b'v' | b'r' => {
                let slot = values.entry(id).or_insert_with(|| {
                    value_ids.push(id);
                    value_ids.len() - 1
                });
                if kind == b'v' {
                    let _ = write!(output, "region_refs[{slot}]");
                } else {
                    let _ = write!(output, "{slot}");
                }
            }
            b'p' => {
                let slot = params.entry(id).or_insert_with(|| {
                    param_ids.push(id);
                    param_ids.len() - 1
                });
                let _ = write!(output, "region_refs[M4_PARAM_BASE + {slot}]");
            }
            b'n' => {
                let next = names.len();
                let _ = write!(output, "{}", names.entry(id).or_insert(next));
            }
            _ => return Err(EmitError::StreamedReferenceMalformed),
        }
    }
    output.push_str(rest);
    if !param_ids.is_empty() {
        output.insert_str(0, &format!("#define M4_PARAM_BASE {}u\n", value_ids.len()));
    }
    if !value_ids.is_empty() || !param_ids.is_empty() {
        steps.push(BINDINGS);
        steps.extend(value_ids);
        steps.extend(param_ids);
    }
    Ok((output, steps))
}
