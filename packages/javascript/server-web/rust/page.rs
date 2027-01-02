use std::future::Future;
use std::pin::Pin;

use wasm_bindgen::prelude::*;

use crate::boot::{self, Mount};

#[link(wasm_import_module = "./platform.mjs")]
unsafe extern "C" {
    fn pie_now() -> f64;
    fn pie_wake();
}

unsafe extern "C" {
    fn __wasm_call_ctors();
}

fn clock_ms() -> f64 {
    // SAFETY: a host import with no arguments and no preconditions.
    unsafe { pie_now() }
}

fn clock_ns() -> u64 {
    (clock_ms() * 1_000_000.0) as u64
}

fn wake() {
    // SAFETY: a host import with no arguments and no preconditions.
    unsafe { pie_wake() }
}

#[wasm_bindgen]
pub fn pie_init(log_filter: Option<String>) {
    // Run the static constructors once; referencing this keeps wasm-ld from wrapping every export to rerun them.
    // SAFETY: called once, before any other export runs.
    unsafe { __wasm_call_ctors() };
    console_error_panic_hook::set_once();
    crate::log::install(log_filter.as_deref().unwrap_or("info"));
    web_std::time::set_clock(clock_ms);
    web_std::time::set_wall_clock(js_sys::Date::now);
    web_std::executor::set_wake_hook(wake);
    wasmtime_web::set_clock(clock_ns);
    wasmtime_web::set_wall_clock(|| (js_sys::Date::now() * 1_000_000.0) as u64);
    std::mem::forget(server::on_fatal_shard_fault(std::sync::Arc::new(|why| {
        device_lost(&why);
    })));
    tracing::info!("pie web host initialised");
}

/// Runs what is ready. The milliseconds until the next tick is due; -1, none
/// is; -2, one is as soon as the page had its turn: a task gave up its own,
/// waiting for what the page brings (a buffer mapped).
#[unsafe(no_mangle)]
pub extern "C" fn pie_tick() -> f64 {
    wasmtime_web::fire_due_timers();
    let next = web_std::tick(100_000);
    if web_std::executor::gave_up_a_turn() {
        return -2.0;
    }
    // Read after the tick: a guest the tick ran may have set a timer (a WASI
    // clock wait), which the page must wake for; read before it, that timer
    // went unseen and the page slept with no tick to come.
    let wasi_next = wasmtime_web::next_timer();
    let now = wasmtime_web::now();
    let wasi_ms = wasi_next.map(|deadline| deadline.saturating_sub(now) as f64 / 1_000_000.0);
    let rt_ms = next.map(|d| d.as_secs_f64() * 1000.0);
    match (rt_ms, wasi_ms) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => -1.0,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pie_fiber_entry(entry: usize, arg0: *mut u8, top: *mut u8) -> *mut u8 {
    wasmtime_web::fiber_entry(entry, arg0, top)
}

fn promise<F>(future: F) -> js_sys::Promise
where
    F: Future<Output = anyhow::Result<JsValue>> + 'static,
{
    let mut settle = None;
    let promise = js_sys::Promise::new(&mut |resolve, reject| {
        settle = Some((resolve, reject));
    });
    let (resolve, reject) = settle.expect("Promise constructor calls its executor");
    web_std::spawn(async move {
        match future.await {
            Ok(value) => {
                let _ = resolve.call1(&JsValue::UNDEFINED, &value);
            }
            Err(error) => {
                tracing::error!("{error:#}");
                let _ = reject.call1(
                    &JsValue::UNDEFINED,
                    &JsValue::from_str(&format!("{error:#}")),
                );
            }
        }
    });
    promise
}

mod lazy {
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::task::{Context, Poll, Waker};

    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_namespace = __pieHost, js_name = fetchRange)]
        fn fetch_range(offset: f64, len: f64, request: u32);
        #[wasm_bindgen(js_namespace = __pieHost, js_name = fetchDriver)]
        fn fetch_driver(name: &str, request: u32);
        #[wasm_bindgen(js_namespace = __pieHost, js_name = compiledDriver)]
        fn compiled_driver(name: &str) -> Option<js_sys::Uint8Array>;
        #[wasm_bindgen(js_namespace = __pieHost, js_name = fetchShared)]
        fn fetch_shared(driver: &str, name: &str, request: u32);
        #[wasm_bindgen(js_namespace = __pieHost, js_name = hasShared)]
        fn has_shared(driver: &str, name: &str) -> bool;
    }

    struct Slot {
        result: Option<Result<js_sys::Uint8Array, String>>,
        waker: Option<Waker>,
    }

    thread_local! {
        static RANGES: RefCell<HashMap<u32, Slot>> = RefCell::new(HashMap::new());
        static NEXT: Cell<u32> = const { Cell::new(1) };
    }

    pub fn fetch(offset: u64, into: &mut [u8]) -> Result<(), String> {
        if !web_std::thread::in_green_thread() {
            return Err(
                "a lazily mounted artifact was read off a green thread, where the page \
                 cannot serve it"
                    .into(),
            );
        }
        tracing::debug!(offset, len = into.len(), "range requested");
        let bytes = asked(|request| fetch_range(offset as f64, into.len() as f64, request))?;
        if bytes.length() as usize != into.len() {
            return Err(format!(
                "the page served {} bytes for the range {offset}+{}",
                bytes.length(),
                into.len()
            ));
        }
        bytes.copy_to(into);
        Ok(())
    }

    /// The driver the bundle ships as `<name>.wasm`, fetched by the page, and
    /// its compiled form with it where the page was given one.
    pub fn driver(name: &str) -> Result<Vec<u8>, String> {
        if !web_std::thread::in_green_thread() {
            return Err(
                "a driver was asked for off a green thread, where the page cannot \
                 fetch it"
                    .into(),
            );
        }
        let component = asked(|request| fetch_driver(name, request))?.to_vec();
        if let Some(compiled) = compiled_driver(name) {
            runtime::inferlet::program::add_precompiled(&component, compiled.to_vec());
        }
        Ok(component)
    }

    /// The file `name` the bundle ships beside the driver `driver`, fetched by
    /// the page: none where it ships none of that name.
    pub fn shared(driver: String, name: String) -> runtime::inferlet::shared::Fetching {
        Box::pin(async move {
            if !has_shared(&driver, &name) {
                return Ok(None);
            }
            let request = sent(|request| fetch_shared(&driver, &name, request));
            std::future::poll_fn(|cx| answered(request, cx).map_ok(|bytes| Some(bytes.to_vec())))
                .await
        })
    }

    /// What the page answers the request `ask` sends under the id it is given,
    /// waited for on this green thread.
    fn asked(ask: impl FnOnce(u32)) -> Result<js_sys::Uint8Array, String> {
        let request = sent(ask);
        web_std::block_on_poll(|cx| answered(request, cx))
    }

    /// The id of the request `ask` sends.
    fn sent(ask: impl FnOnce(u32)) -> u32 {
        let request = NEXT.with(|next| {
            let id = next.get();
            next.set(id.wrapping_add(1).max(1));
            id
        });
        RANGES.with(|ranges| {
            ranges.borrow_mut().insert(
                request,
                Slot {
                    result: None,
                    waker: None,
                },
            )
        });
        ask(request);
        request
    }

    /// What the page answered `request`, once it has.
    fn answered(request: u32, cx: &mut Context<'_>) -> Poll<Result<js_sys::Uint8Array, String>> {
        RANGES.with(|ranges| {
            let mut ranges = ranges.borrow_mut();
            let slot = ranges
                .get_mut(&request)
                .expect("a parked request keeps its slot");
            match slot.result.take() {
                Some(answer) => {
                    ranges.remove(&request);
                    Poll::Ready(answer)
                }
                None => {
                    slot.waker = Some(cx.waker().clone());
                    Poll::Pending
                }
            }
        })
    }

    pub fn answer(request: u32, result: Result<js_sys::Uint8Array, String>) {
        let waker = RANGES.with(|ranges| {
            let mut ranges = ranges.borrow_mut();
            match ranges.get_mut(&request) {
                Some(slot) => {
                    slot.result = Some(result);
                    slot.waker.take()
                }
                None => {
                    tracing::warn!(request, "a range was answered for no pending request");
                    None
                }
            }
        });
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

#[wasm_bindgen]
pub fn pie_range_ready(request: u32, bytes: js_sys::Uint8Array) {
    lazy::answer(request, Ok(bytes));
}

#[wasm_bindgen]
pub fn pie_range_failed(request: u32, error: String) {
    lazy::answer(request, Err(error));
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = __pieHost, js_name = keepFile)]
    fn keep_file(path: &str, text: &str);
    #[wasm_bindgen(js_namespace = __pieHost, js_name = deviceLost)]
    fn device_lost(why: &str);
}

#[wasm_bindgen]
#[allow(
    clippy::too_many_arguments,
    reason = "the page's script hands each by itself"
)]
pub fn pie_boot_lazy(
    config_toml: String,
    model_name: String,
    len: f64,
    models_json: String,
    packages_json: String,
    drivers_json: String,
    profile_path: String,
    profile_text: Option<String>,
) -> js_sys::Promise {
    promise(async move {
        type Files = std::collections::BTreeMap<String, String>;
        runtime::catalog::ship(serde_json::from_str::<Files>(&models_json)?)?;
        server::translate::ship_drivers(
            serde_json::from_str(&drivers_json)?,
            lazy::driver,
            lazy::shared,
        );
        let packages: Files = serde_json::from_str(&packages_json)?;
        if !packages.is_empty() {
            runtime::catalog::overlay(packages)?;
        }
        // What a visit before measured of this device, and the page told to
        // keep what this one does.
        #[cfg(target_arch = "wasm32")]
        profile::files::seed(profile_path.as_ref(), profile_text, |path, text| {
            keep_file(&path.display().to_string(), text);
        });
        #[cfg(not(target_arch = "wasm32"))]
        let _ = profile_text;
        let (config, doc) = crate::engine::parse_config(&config_toml, &profile_path)?;
        // Asked for now, and waited for once the model's program is read.
        let device = config.engine.then(|| {
            let mut asked = web_std::spawn(crate::engine::request(doc));
            let device = move || {
                let asked = web_std::block_on_poll(|cx| Pin::new(&mut asked).poll(cx));
                asked.map_err(anyhow::Error::from).flatten()
            };
            Box::new(device) as boot::Asked
        });
        let mount = Mount {
            len: len as u64,
            fetch: Box::new(lazy::fetch),
        };
        let summary = boot::boot(config, &model_name, mount, device).await?;
        Ok(JsValue::from_str(&serde_json::to_string(&summary)?))
    })
}

#[wasm_bindgen]
pub fn pie_install_program(bytes: Vec<u8>, file: String) -> js_sys::Promise {
    use runtime::inferlet::program::{self, Namespace};
    promise(async move {
        let program = program::add(Namespace::System, &file, bytes).await?;
        Ok(JsValue::from_str(&program.pinned()))
    })
}

/// Hand the runtime a language component (`python`, `javascript`) from
/// bytes: this host reads no files, so a script inferlet can only run once
/// the page has installed its language component this way.
#[wasm_bindgen]
pub fn pie_install_language(
    language: String,
    component: Vec<u8>,
    precompiled: Option<Vec<u8>>,
) -> js_sys::Promise {
    promise(async move {
        let language = runtime::inferlet::program::Language::parse(&language)?;
        runtime::inferlet::program::add_language(language, component).await?;
        if let Some(precompiled) = precompiled {
            runtime::inferlet::program::add_precompiled_language(language, precompiled).await?;
        }
        Ok(JsValue::from_str(language.name()))
    })
}

/// A component compiled for the engine a tab runs inferlets on, for
/// `pie_install_language`'s `precompiled` and for the drivers a boot is
/// given. Compiling takes seconds in a tab; a site can do it once at build time
/// (this needs no boot and no GPU, so it runs in Node too) and serve the
/// result next to the source.
#[wasm_bindgen]
pub fn pie_precompile_component(component: Vec<u8>) -> Result<Vec<u8>, JsError> {
    let engine = runtime::bootstrap::browser_wasm_engine();
    runtime::inferlet::program::precompile_component(&engine, &component)
        .map_err(|e| JsError::new(&format!("{e:#}")))
}

#[wasm_bindgen]
pub fn pie_open_session() -> Result<u32, JsError> {
    runtime::server::open_session().map_err(|e| JsError::new(&format!("{e:#}")))
}

#[wasm_bindgen]
pub fn pie_close_session(session: u32) {
    runtime::server::close_session(session);
}

#[wasm_bindgen]
pub fn pie_send_frame(session: u32, frame: js_sys::Uint8Array) -> Result<(), JsError> {
    server::send_frame(session, &frame.to_vec()).map_err(|e| JsError::new(&format!("{e:#}")))
}

#[wasm_bindgen]
pub fn pie_recv_frames(session: u32, max_wait_ms: u32, max: u32) -> js_sys::Promise {
    promise(async move {
        let frames = js_sys::Array::new();
        for bytes in server::recv_frames(session, u64::from(max_wait_ms), max as usize).await? {
            frames.push(&js_sys::Uint8Array::from(bytes.as_slice()));
        }
        Ok(frames.into())
    })
}
