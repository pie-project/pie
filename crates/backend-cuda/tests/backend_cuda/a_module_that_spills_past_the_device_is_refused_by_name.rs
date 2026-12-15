//! A module whose threads spill to local memory has the reservation for it
//! grown at load, or is refused there by name: never a bare OUT_OF_MEMORY
//! from its first launch. The driver reserves a thread's spill for every
//! thread the device holds at once (a fused region of many lanes spills
//! kilobytes a thread, and the pool leaves little of the device free).

use backend_cuda::Fault;
use backend_cuda::device::{Buffer, Context};
use backend_cuda::program::Module;
use backend_cuda::program::launch::{Args, launch};

/// A kernel whose every thread keeps `bytes` of local memory, read back so
/// the compiler cannot drop it.
fn spilling(bytes: u32) -> Vec<u8> {
    format!(
        ".version 8.0
.target sm_80
.address_size 64
.visible .entry spill(.param .u64 out)
{{
    .local .align 4 .b8 keep[{bytes}];
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    mov.u32 %r1, %tid.x;
    mov.u64 %rd1, keep;
    mul.wide.u32 %rd2, %r1, 4;
    and.b64 %rd2, %rd2, {mask};
    add.u64 %rd3, %rd1, %rd2;
    st.local.u32 [%rd3], %r1;
    ld.local.u32 %r2, [%rd1];
    ld.param.u64 %rd4, [out];
    cvta.to.global.u64 %rd4, %rd4;
    st.global.u32 [%rd4], %r2;
    ret;
}}
\0",
        mask = u64::from(bytes - 4) & !3,
    )
    .into_bytes()
}

#[test]
fn a_module_that_spills_past_the_device_is_refused_by_name() {
    if !backend_cuda::device::present() {
        eprintln!("no device: skipping");
        return;
    }
    let context = Context::bind(0, None).expect("a device context");
    let out = Buffer::zeroed(4).expect("a buffer");
    // What loads, launches: its reservation was made at load.
    let launches = |module: &Module| {
        let mut args = Args::new();
        args.ptr(out.ptr());
        launch(module, 1, 1024, &mut args, 1, context.stream())
            .and_then(|()| context.synchronize())
            .expect("a module that loaded launches");
    };
    // A little: it loads, its reservation grown where it passed the limit.
    launches(&Module::load(&spilling(4096), "spill", 0).expect("a 4 KiB spill loads"));
    // Near the most a thread may spill: past what the device holds for
    // every thread at once on any card this suite runs on (a 512 KiB
    // thread on 128 multiprocessors of 1536 threads is 96 GiB).
    match Module::load(&spilling(500 * 1024), "spill", 0) {
        Err(Fault::Spill { entry, need, have }) => {
            assert_eq!(entry, "spill");
            assert!(need >= 500 * 1024, "{need}");
            assert!(have < need, "{have} of {need}");
        }
        Err(other) => panic!("refused by name as a spill, not {other}"),
        // A device with the room: then it launches.
        Ok(module) => launches(&module),
    }
}
