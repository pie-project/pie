//! What a start tells whoever waits for it.

/// Its log target, at `info`.
pub const TARGET: &str = "pie::start";

/// The log filter of pie inside another program, unless `RUST_LOG` names one:
/// warnings, and what a start waits on.
pub const EMBEDDED_LOG: &str = "warn,pie::start=info";

/// A kernel is about to be compiled for `device`: said once a process.
pub fn compiling(device: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            target: TARGET,
            "compiling kernels for this device ({device}): a first start takes a minute or more \
             over them, later ones read them back"
        );
    });
}
