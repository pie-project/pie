//! An engine fires a fused op where its kernel pack declares both the pattern
//! it fuses and a kernel for it: an arm of its dispatch that lacks either is
//! never reached, and what the op was to replace runs in its place.

use std::collections::BTreeSet;

use poem_compiler::kernels::{builtin_patterns, builtin_specs};

const GPU: &str = include_str!("../../../backend-gpu/src/dispatch/custom.rs");
const METAL: &str = include_str!("../../../backend-metal/src/dispatch/custom.rs");
const XLA: &str = include_str!("../../../backend-xla/src/dispatch/custom.rs");

/// Each kernel pack and the dispatch that serves it by its symbols' names.
/// (CUDA's fires what its pack declares, by no name of its own.)
const ENGINES: [(&str, &str); 4] = [
    ("vulkan", GPU),
    ("wgpu", GPU),
    ("metal", METAL),
    ("xla", XLA),
];

/// What an engine serves and leaves undeclared on purpose, `(pack, symbol)`:
/// XLA corrects by an adapter op by op, `linear.indexed_matmul` gathering the
/// adapter's plane.
const UNDECLARED: [(&str, &str); 1] = [("xla", "fused.lora_shrink_expand")];

/// The symbols `dispatch` names in its match arms.
fn served(dispatch: &str) -> BTreeSet<&str> {
    dispatch
        .lines()
        .filter_map(|line| {
            let arm = line.trim_start();
            arm.strip_prefix("| ").unwrap_or(arm).strip_prefix('"')
        })
        .filter_map(|arm| arm.split_once('"'))
        .map(|(symbol, _)| symbol)
        .filter(|symbol| symbol.starts_with("fused."))
        .collect()
}

#[test]
fn every_symbol_a_dispatch_serves_is_declared_by_its_pack() {
    let mut undeclared = Vec::new();
    for (pack, dispatch) in ENGINES {
        let served = served(dispatch);
        assert!(served.len() > 20, "{pack}: the arms read: {served:?}");
        let fused: BTreeSet<&str> = (builtin_patterns(pack).iter())
            .map(|pattern| pattern.symbol.as_str())
            .collect();
        let fired: BTreeSet<&str> = (builtin_specs(pack).iter())
            .map(|spec| spec.symbol.as_str())
            .collect();
        for symbol in served {
            let (fused, fired) = (fused.contains(symbol), fired.contains(symbol));
            let left = UNDECLARED.contains(&(pack, symbol));
            if left == (fused && fired) {
                undeclared.push(format!(
                    "{pack}: `{symbol}`, pattern {fused}, kernel {fired}, left out {left}"
                ));
            }
        }
    }
    assert!(
        undeclared.is_empty(),
        "served by a dispatch and not declared by its pack:\n{}",
        undeclared.join("\n")
    );
}
