#!/bin/sh
# Run from any directory. Pass --design PATH relative to the spec workspace.
set -eu
cd "$(dirname "$0")/.."

python3 checks/dependencies.py "$@"
cargo fmt --all --check
cargo fmt --manifest-path tools/spec-macros/Cargo.toml --check
cargo clippy --locked --offline --workspace --all-targets --features draft -- -D warnings
cargo clippy --locked --offline --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked --offline --manifest-path tools/spec-macros/Cargo.toml --all-targets -- -D warnings
cargo test --locked --offline --manifest-path tools/spec-macros/Cargo.toml
cargo test --locked --offline -p tokenizer -p grammar -p inferlet --features draft --tests --quiet
cargo check --locked --offline -p inferlet-host --features draft,tokenizer --quiet
cargo check --locked --offline -p inferlet-host --features draft,grammar --quiet
for mode in draft draft,dsp draft,image draft,audio draft,video; do
    cargo test --locked --offline -p media --no-default-features --features "$mode" --tests --quiet
done
for mode in media-image media-audio media-video media; do
    cargo check --locked --offline -p inferlet-host --features "draft,$mode" --quiet
done
cargo test --locked --offline -p model --no-default-features --features draft --quiet
cargo test --locked --offline -p weights --no-default-features --features draft --quiet
cargo test --locked --offline --workspace --all-features --tests --quiet
if command -v z3 >/dev/null 2>&1; then
    python3 checks/lifetime.py
else
    echo "Skipped bounded lifetime replay (z3 unavailable)." >&2
fi
RUSTDOCFLAGS="-D warnings" cargo doc --locked --offline --workspace --all-features --no-deps --quiet

# A failing compiler invocation counts only if our diagnostic actually fired.
log=$(mktemp)
trap 'rm -f "$log"' EXIT
reject_sketch() {
    if cargo check --locked --offline -p units "$@" >"$log" 2>&1 ||
        ! grep -q 'replace the sketch with a body before shipping' "$log"; then
        cat "$log" >&2
        echo "Expected the draft guard to reject this build" >&2
        exit 1
    fi
}
reject_sketch
reject_sketch --release --all-features
echo "Sketch guards passed."
