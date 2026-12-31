//! What a start tells whoever waits for it.

/// Its log target, at `info`.
pub const TARGET: &str = "pie::start";

/// The log filter of pie inside another program, unless `RUST_LOG` names one:
/// warnings, and what a start waits on.
pub const EMBEDDED_LOG: &str = "warn,pie::start=info";

/// A kernel is about to be compiled for `device`: said once a process.
pub fn compiling(device: &str) {
    compiling_over(device, "a minute or more");
}

/// As [`compiling`], where a first start takes `long` over its kernels.
pub fn compiling_over(device: &str, long: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            target: TARGET,
            "preparing kernels for this device ({device}): a first start takes {long} over them, \
             later ones read them back"
        );
    });
}
