//! Records every launch of each program's naming walk, two layers of each, to
//! the file `PIE_RECORD_LAUNCHES` names; `PIE_RECORD_ONLY` holds the entries
//! to those whose names hold it. Not asked for, it does nothing.

use crate::model_logits;
use backend_gpu::recorder;

#[test]
fn record_launches() {
    if !recorder::on() {
        return;
    }
    let only = std::env::var("PIE_RECORD_ONLY").unwrap_or_default();
    let device = crate::gpu::device_boot();
    for entry in poem_compiler::catalog::entries() {
        if !entry.contains(&only) {
            continue;
        }
        recorder::head(&format!("load {entry}"));
        let named = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let fixture = model_logits::fixture(entry, Some(2));
            let named = model_logits::named(&fixture, &device);
            let _ = std::fs::remove_file(&fixture.container);
            named
        }));
        let said = match named {
            Ok(Ok(kernels)) => format!("{kernels} kernels"),
            Ok(Err(why)) => why,
            Err(why) => (why.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic of no words".to_string()),
        };
        recorder::head(&format!("  {said}"));
        recorder::end();
        eprintln!("{entry}: {said}");
    }
}
