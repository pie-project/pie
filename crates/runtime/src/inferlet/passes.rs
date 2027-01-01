//! What a mounted driver tells before its model is loaded: the pass it asks
//! of each voxel input under its route's arguments (`interface passes`),
//! which a load seats the model by. The driver runs once for it and is
//! dropped. Of the host it has what any program may ask of one, random
//! numbers, clocks and its own output, which goes nowhere: another import it
//! calls (pie's own, a file, the network) ends it.

use std::pin::pin;
use std::sync::{Mutex, RwLock};
use std::task::{Context, Poll, Waker};

use anyhow::{Result, anyhow, bail};
use poem_ir::{Def, InputAxis, RowCount, RuntimeInput, Trace};
use wasmtime::component::{Component, ComponentType, Lift, Linker, Lower, ResourceTable};
use wasmtime_wasi::{WasiCtx, WasiCtxView, WasiView};

const INTERFACE: &str = "pie:inferlet/passes@0.7.0";

/// A driver to ask: the name it is said by, its component, and the arguments
/// its route gives it.
#[derive(Debug, Clone)]
pub struct Asked {
    pub driver: String,
    pub component: &'static [u8],
    pub args: serde_json::Value,
}

/// Those the next load asks.
static ASKED: RwLock<Vec<Asked>> = RwLock::new(Vec::new());

/// The sandbox's engine where a boot made it before its load, for the
/// bootstrap to run on: a driver compiled for one is compiled for both.
static ENGINE: Mutex<Option<wasmtime::Engine>> = Mutex::new(None);

#[derive(ComponentType, Lower)]
#[component(record)]
struct Input {
    id: u32,
    name: String,
    width: u32,
    whole: Option<u32>,
    readings: Vec<Vec<(String, String)>>,
}

/// The pass a driver asks of one input.
#[derive(ComponentType, Lift, Debug, Clone, Copy, PartialEq, Eq)]
#[component(variant)]
pub enum Pass {
    /// What is past one pass's seat is read in tiles: a pass seats this many
    /// voxels at least.
    #[component(name = "tile")]
    Tile(u32),
    /// Runs of this many voxels at most, a pass each.
    #[component(name = "run")]
    Run(u32),
}

/// The next load asks `drivers`, on `engine`.
pub fn ask_at_load(drivers: Vec<Asked>, engine: wasmtime::Engine) {
    *ASKED.write().unwrap() = drivers;
    *ENGINE.lock().unwrap() = Some(engine);
}

/// The engine [`ask_at_load`] left, once.
pub(crate) fn take_engine() -> Option<wasmtime::Engine> {
    ENGINE.lock().unwrap().take()
}

pub(crate) fn reset() {
    ASKED.write().unwrap().clear();
    take_engine();
}

/// `trace`, of a model publishing `meta`, its inputs stating the passes the
/// drivers of the boot ask of them.
pub(crate) fn stated_at_load(trace: &mut Trace, meta: &str) -> Result<()> {
    let drivers = ASKED.read().unwrap().clone();
    if drivers.is_empty() {
        return Ok(());
    }
    let engine = ENGINE.lock().unwrap().clone().unwrap_or_default();
    state(trace, meta, &drivers, &engine)
}

/// `trace`, of a model publishing `meta`, its inputs stating the passes
/// `drivers` ask of them: of two that ask one input, the larger, which holds
/// both.
///
/// # Errors
///
/// A driver that refuses its arguments, or asks a pass of an input that
/// states no largest, by the driver's name.
pub fn state(
    trace: &mut Trace,
    meta: &str,
    drivers: &[Asked],
    engine: &wasmtime::Engine,
) -> Result<()> {
    let whole: Vec<Option<RowCount>> = trace.inputs.iter().map(|input| input.rows).collect();
    for asked in drivers {
        let said = |why: String| anyhow!("driver `{}`: {why}", asked.driver);
        let inputs = declared(trace, &whole);
        if inputs.is_empty() {
            continue;
        }
        let answer = ask(engine, asked, meta, inputs).map_err(|why| said(format!("{why:#}")))?;
        for (id, pass) in answer {
            let Some(stated) = whole.get(id as usize) else {
                return Err(said(format!("it asks a pass of input {id}, which is none")));
            };
            let input = &mut trace.inputs[id as usize];
            let rows = passed(*stated, pass)
                .map_err(|why| said(format!("it asks {pass:?} of `{}`: {why}", input.name)))?;
            let of_a_pass = |rows: Option<RowCount>| match rows {
                Some(RowCount::Tiled { tile, .. }) => tile,
                Some(RowCount::Sized { most, of: Some(_) }) => most,
                _ => 0,
            };
            let asked_before = input.rows != *stated;
            if !asked_before || of_a_pass(Some(rows)) > of_a_pass(input.rows) {
                input.rows = Some(rows);
            }
        }
    }
    // (a clip read in parts is not made in one pass)
    if trace.inputs.iter().map(|input| input.rows).ne(whole)
        && let Some(decode) =
            (trace.facts.default_fire.as_mut()).and_then(|fire| fire.decode.as_mut())
        && let Some(frames) = poem::meta::a_period(meta)
    {
        decode.frames = frames;
    }
    Ok(())
}

/// [`state`] of `trace` by `asked` alone, on an engine of its own: what a
/// load would seat, told where nothing is loaded.
///
/// # Errors
///
/// As [`state`].
pub fn state_alone(trace: &mut Trace, meta: &str, asked: &Asked) -> Result<()> {
    let drivers = std::slice::from_ref(asked);
    state(trace, meta, drivers, &wasmtime::Engine::default())
}

/// The rows an input stating `stated` states where `pass` is asked of it.
fn passed(stated: Option<RowCount>, pass: Pass) -> Result<RowCount> {
    let whole = match stated {
        Some(
            RowCount::Most(n)
            | RowCount::Sized { most: n, of: None }
            | RowCount::Sized { of: Some(n), .. }
            | RowCount::Tiled { most: n, .. },
        ) => n,
        _ => bail!("the program states no largest it is a part of"),
    };
    Ok(match pass {
        Pass::Tile(0) | Pass::Run(0) => bail!("a pass reads some voxels"),
        Pass::Tile(n) => RowCount::Tiled {
            most: whole,
            tile: n.min(whole),
        },
        Pass::Run(n) => RowCount::Sized {
            most: n.min(whole),
            of: Some(whole),
        },
    })
}

/// `trace`'s voxel inputs, each stating `whole`'s largest, with the switches
/// of every lane that reads it.
fn declared(trace: &Trace, whole: &[Option<RowCount>]) -> Vec<Input> {
    let mut inputs: Vec<(Input, Vec<usize>)> = Vec::new();
    for (at, value) in trace.values.iter().enumerate() {
        let Def::Input(RuntimeInput::Guest {
            id,
            axis: InputAxis::Voxel,
            width,
            ..
        }) = &value.def
        else {
            continue;
        };
        if let Some((_, values)) = inputs.iter_mut().find(|(input, _)| input.id == *id) {
            values.push(at);
            continue;
        }
        let rows = whole.get(*id as usize).copied().flatten();
        inputs.push((
            Input {
                id: *id,
                name: trace.inputs[*id as usize].name.clone(),
                width: *width,
                whole: rows.and_then(|rows| match rows {
                    RowCount::Sized { of: Some(of), .. } => Some(of),
                    rows => rows.most(),
                }),
                readings: Vec::new(),
            },
            vec![at],
        ));
    }
    let mut read = Vec::new();
    let mut readers: Vec<Vec<&poem_ir::Guard>> = vec![Vec::new(); inputs.len()];
    for node in &trace.nodes {
        read.clear();
        poem_ir::Operands::inputs(&node.op, &mut read);
        for (guards, (_, values)) in readers.iter_mut().zip(&inputs) {
            if read.iter().any(|v| values.contains(&(v.0 as usize))) {
                guards.push(&node.guard);
            }
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for request in trace.facts.requests() {
        let word = trace.facts.word(&request);
        let switches: Vec<(String, String)> = (trace.facts.switches.iter())
            .map(|decl| {
                let value = request.switch(&decl.name);
                (
                    decl.name.clone(),
                    value.unwrap_or(decl.default_value()).into(),
                )
            })
            .collect();
        for ((input, _), guards) in inputs.iter_mut().zip(&readers) {
            if guards.iter().any(|guard| guard.holds(word))
                && seen.insert((input.id, switches.clone()))
            {
                input.readings.push(switches.clone());
            }
        }
    }
    inputs.into_iter().map(|(input, _)| input).collect()
}

/// What stands behind a driver asked: no argument, variable, file or address.
struct Alone {
    wasi: WasiCtx,
    table: ResourceTable,
}

impl WasiView for Alone {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.wasi,
            table: &mut self.table,
        }
    }
}

/// The imports of `component`, as a driver asked has them.
fn linked(engine: &wasmtime::Engine, component: &Component) -> Result<Linker<Alone>> {
    let mut linker: Linker<Alone> = Linker::new(engine);
    // (no terminal: what is stubbed below stubs its resource everywhere a
    // component names it, and would name WASI's own in one place alone)
    #[cfg(target_arch = "wasm32")]
    {
        use wasmtime_wasi::p3::bindings::cli::{environment, exit, stderr, stdout};
        use wasmtime_wasi::p3::bindings::clocks::{monotonic_clock, system_clock};
        use wasmtime_wasi::p3::bindings::random::{insecure, insecure_seed, random};
        use wasmtime_wasi::{WasiWeb, WasiWebView};
        environment::add_to_linker::<_, WasiWeb>(&mut linker, Alone::wasi_web)?;
        exit::add_to_linker::<_, WasiWeb>(&mut linker, Alone::wasi_web)?;
        stdout::add_to_linker::<_, WasiWeb>(&mut linker, Alone::wasi_web)?;
        stderr::add_to_linker::<_, WasiWeb>(&mut linker, Alone::wasi_web)?;
        random::add_to_linker::<_, WasiWeb>(&mut linker, Alone::wasi_web)?;
        insecure::add_to_linker::<_, WasiWeb>(&mut linker, Alone::wasi_web)?;
        insecure_seed::add_to_linker::<_, WasiWeb>(&mut linker, Alone::wasi_web)?;
        monotonic_clock::add_to_linker::<_, WasiWeb>(&mut linker, Alone::wasi_web)?;
        system_clock::add_to_linker::<_, WasiWeb>(&mut linker, Alone::wasi_web)?;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use wasmtime_wasi::cli::{WasiCli, WasiCliView};
        use wasmtime_wasi::p3::bindings::cli::{environment, exit, stderr, stdout};
        use wasmtime_wasi::p3::{clocks, random};
        environment::add_to_linker::<_, WasiCli>(&mut linker, Alone::cli)?;
        exit::add_to_linker::<_, WasiCli>(&mut linker, Alone::cli)?;
        stdout::add_to_linker::<_, WasiCli>(&mut linker, Alone::cli)?;
        stderr::add_to_linker::<_, WasiCli>(&mut linker, Alone::cli)?;
        random::add_to_linker(&mut linker)?;
        clocks::add_to_linker(&mut linker)?;
        // (no timer runs under [`at_once`]: a wait is one that never ends)
        linker.allow_shadowing(true);
        let mut clock = linker.instance("wasi:clocks/monotonic-clock@0.3.0")?;
        for wait in ["wait-until", "wait-for"] {
            clock.func_wrap_concurrent(wait, |_, (_,): (u64,)| {
                Box::pin(std::future::pending::<wasmtime::Result<()>>())
            })?;
        }
        linker.allow_shadowing(false);
    }
    linker.define_unknown_imports_as_traps(component)?;
    Ok(linker)
}

/// What `asked` answers of `inputs`; nothing where it exports no `passes`.
fn ask(
    engine: &wasmtime::Engine,
    asked: &Asked,
    meta: &str,
    inputs: Vec<Input>,
) -> Result<Vec<(u32, Pass)>> {
    let component = match super::program::precompiled(engine, asked.component) {
        Some(component) => component,
        None => Component::new(engine, asked.component)?,
    };
    let linker = linked(engine, &component)?;
    let alone = Alone {
        wasi: WasiCtx::builder().build(),
        table: ResourceTable::new(),
    };
    let mut store = wasmtime::Store::new(engine, alone);
    at_once(async {
        let instance = linker.instantiate_async(&mut store, &component).await?;
        let Some((_, passes)) = instance.get_export(&mut store, None, INTERFACE) else {
            return Ok(Vec::new());
        };
        let Some((_, export)) = instance.get_export(&mut store, Some(&passes), "passes") else {
            return Ok(Vec::new());
        };
        type Answer = Result<Vec<(u32, Pass)>, String>;
        let passes =
            instance.get_typed_func::<(&str, &str, &[Input]), (Answer,)>(&mut store, &export)?;
        let args = asked.args.to_string();
        let (answer,) = passes
            .call_async(&mut store, (args.as_str(), meta, inputs.as_slice()))
            .await?;
        answer.map_err(|why| anyhow!(why))
    })
}

/// `future`'s end, which nothing outside it is waited for.
fn at_once<T>(future: impl Future<Output = Result<T>>) -> Result<T> {
    let mut future = pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    // (a guest's fiber may yield; nothing else suspends it)
    for _ in 0..1 << 20 {
        if let Poll::Ready(end) = future.as_mut().poll(&mut cx) {
            return end;
        }
    }
    bail!("its `passes` waits for what is not there before the model is loaded")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A driver whose `passes` seeds a hash map, as any reading JSON does, and
    /// reads the clock.
    const SEEDED: &str = r#"(component
      (import "wasi:random/insecure-seed@0.3.0" (instance $random
        (export "get-insecure-seed" (func (result (tuple u64 u64))))))
      (import "wasi:clocks/monotonic-clock@0.3.0" (instance $clock
        (export "now" (func (result u64)))))
      (import "pie:inferlet/model@0.7.0" (instance (export "name" (func (result string)))))
      (core module $libc
        (memory (export "memory") 1)
        (global $top (mut i32) (i32.const 1024))
        (func (export "realloc") (param i32 i32 i32 i32) (result i32)
          (global.set $top (i32.and (i32.add (global.get $top) (i32.const 7)) (i32.const -8)))
          (global.get $top)
          (global.set $top (i32.add (global.get $top) (local.get 3)))))
      (core instance $libc (instantiate $libc))
      (alias core export $libc "memory" (core memory $memory))
      (core func $seed (canon lower (func $random "get-insecure-seed") (memory $memory)))
      (core func $now (canon lower (func $clock "now")))
      (core module $driver
        (import "host" "seed" (func $seed (param i32)))
        (import "host" "now" (func $now (result i64)))
        (import "host" "memory" (memory 1))
        (func (export "passes") (param i32 i32 i32 i32 i32 i32) (result i32)
          (call $seed (i32.const 64))
          (drop (call $now))
          ;; ok([(0, run(7))])
          (i32.store (i32.const 4) (i32.const 32))
          (i32.store (i32.const 8) (i32.const 1))
          (i32.store (i32.const 36) (i32.const 1))
          (i32.store (i32.const 40) (i32.const 7))
          (i32.const 0)))
      (core instance $driver (instantiate $driver (with "host" (instance
        (export "seed" (func $seed))
        (export "now" (func $now))
        (export "memory" (memory $memory))))))
      (type $input (record (field "id" u32) (field "name" string) (field "width" u32)
        (field "whole" (option u32))
        (field "readings" (list (list (tuple string string))))))
      (type $pass (variant (case "tile" u32) (case "run" u32)))
      (func $passes
        (param "args" string) (param "meta" string) (param "inputs" (list $input))
        (result (result (list (tuple u32 $pass)) (error string)))
        (canon lift (core func $driver "passes")
          (memory $memory) (realloc (func $libc "realloc"))))
      (component $interface
        (type $input' (record (field "id" u32) (field "name" string) (field "width" u32)
          (field "whole" (option u32))
          (field "readings" (list (list (tuple string string))))))
        (import "input" (type $input (eq $input')))
        (type $pass' (variant (case "tile" u32) (case "run" u32)))
        (import "pass" (type $pass (eq $pass')))
        (import "passes" (func $passes
          (param "args" string) (param "meta" string) (param "inputs" (list $input))
          (result (result (list (tuple u32 $pass)) (error string)))))
        (export $input-out "input" (type $input))
        (export $pass-out "pass" (type $pass))
        (export "passes" (func $passes) (func
          (param "args" string) (param "meta" string) (param "inputs" (list $input-out))
          (result (result (list (tuple u32 $pass-out)) (error string))))))
      (instance $exported (instantiate $interface
        (with "input" (type $input)) (with "pass" (type $pass))
        (with "passes" (func $passes))))
      (export "pie:inferlet/passes@0.7.0" (instance $exported)))"#;

    #[test]
    fn a_driver_asked_its_passes_may_seed_a_map_and_read_the_clock() {
        let asked = Asked {
            driver: "seeded.wasm".into(),
            component: SEEDED.as_bytes(),
            args: serde_json::json!({}),
        };
        let input = Input {
            id: 0,
            name: "latents".into(),
            width: 16,
            whole: Some(100),
            readings: Vec::new(),
        };
        let answer = ask(&wasmtime::Engine::default(), &asked, "{}", vec![input]);
        assert_eq!(answer.expect("it answers"), [(0, Pass::Run(7))]);
    }

    #[test]
    fn a_pass_is_a_part_of_the_largest_its_input_states() {
        let sized = |most, of| RowCount::Sized { most, of };
        for (stated, pass, rows) in [
            (
                sized(100, None),
                Pass::Tile(16),
                RowCount::Tiled {
                    most: 100,
                    tile: 16,
                },
            ),
            (
                RowCount::Most(100),
                Pass::Tile(200),
                RowCount::Tiled {
                    most: 100,
                    tile: 100,
                },
            ),
            (sized(100, None), Pass::Run(16), sized(16, Some(100))),
            (sized(10, Some(100)), Pass::Run(16), sized(16, Some(100))),
        ] {
            assert_eq!(passed(Some(stated), pass).unwrap(), rows);
        }
        assert!(passed(Some(RowCount::Unbounded), Pass::Tile(16)).is_err());
        assert!(passed(None, Pass::Run(16)).is_err());
        assert!(passed(Some(sized(100, None)), Pass::Tile(0)).is_err());
    }
}
