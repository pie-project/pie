#[cfg(not(target_arch = "wasm32"))]
use bytes::Bytes;
#[cfg(not(target_arch = "wasm32"))]
use std::io;
#[cfg(not(target_arch = "wasm32"))]
use std::pin::Pin;
#[cfg(not(target_arch = "wasm32"))]
use std::task::{Context, Poll};
#[cfg(not(target_arch = "wasm32"))]
use tokio::io::AsyncWrite;
#[cfg(not(target_arch = "wasm32"))]
use wasmtime_wasi::async_trait;
#[cfg(not(target_arch = "wasm32"))]
use wasmtime_wasi::cli::IsTerminal;
#[cfg(not(target_arch = "wasm32"))]
use wasmtime_wasi::cli::StdoutStream;
#[cfg(not(target_arch = "wasm32"))]
use wasmtime_wasi::p2::{OutputStream, Pollable, StreamResult};

use std::sync::{Arc, Mutex};

use crate::inferlet::process;

use super::ProcessId;

/// The end of what a guest wrote to stderr, kept whether or not its output
/// streams to a client: a Rust guest writes its panic message there just
/// before it traps, and the trap says it ([`StderrTail::said`]).
#[derive(Clone, Default)]
pub struct StderrTail(Arc<Mutex<String>>);

/// How much of a guest's stderr its tail keeps: a panic message with the
/// WIT error it carries, and the lines just before it.
const STDERR_TAIL_BYTES: usize = 4096;

impl StderrTail {
    #[allow(
        clippy::disallowed_methods,
        reason = "the tail is a log's end, read for a panic's message; one torn by a panic is still read"
    )]
    fn push(&self, text: &str) {
        let mut tail = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tail.push_str(text);
        if tail.len() <= STDERR_TAIL_BYTES {
            return;
        }
        let mut cut = tail.len() - STDERR_TAIL_BYTES;
        while !tail.is_char_boundary(cut) {
            cut += 1;
        }
        // From the first whole line kept, when there is one.
        if let Some(newline) = tail[cut..].find('\n')
            && cut + newline + 1 < tail.len()
        {
            cut += newline + 1;
        }
        tail.drain(..cut);
    }

    /// What the guest last wrote to stderr, trimmed; `None` if nothing.
    #[allow(
        clippy::disallowed_methods,
        reason = "the tail is a log's end, read for a panic's message; one torn by a panic is still read"
    )]
    pub fn said(&self) -> Option<String> {
        let tail = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let said = tail.trim();
        (!said.is_empty()).then(|| said.to_string())
    }
}

/// A route's driver's stderr, said in the worker log a line at a time,
/// each line under the route and the request it serves. A request logs at
/// most [`STDERR_TAIL_BYTES`] of it, what a trap's tail keeps: past that,
/// its lines go to the tail alone, and one line says how much went unlogged.
pub struct RouteLog {
    route: String,
    request: String,
    said: Mutex<RouteSaid>,
}

#[derive(Default)]
struct RouteSaid {
    /// A line not yet ended.
    line: String,
    /// The bytes logged.
    logged: usize,
    /// The bytes past the bound, unlogged.
    unlogged: usize,
}

impl RouteLog {
    #[must_use]
    pub fn new(route: String, request: String) -> Arc<Self> {
        Arc::new(RouteLog {
            route,
            request,
            said: Mutex::default(),
        })
    }

    /// Logs each line `text` ends; returns what of it went unlogged, past
    /// the bound.
    #[allow(
        clippy::disallowed_methods,
        reason = "a driver's log, said line by line; one torn by a panic is still said"
    )]
    fn write(&self, text: &str) -> String {
        let mut said = self
            .said
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        said.line.push_str(text);
        let mut unlogged = String::new();
        while let Some(end) = said.line.find('\n') {
            let line: String = said.line.drain(..=end).collect();
            self.say(&mut said, line, &mut unlogged);
        }
        // A line already past the bound unended: no end of it is logged.
        if said.logged + said.line.len() > STDERR_TAIL_BYTES {
            let line = std::mem::take(&mut said.line);
            self.say(&mut said, line, &mut unlogged);
        }
        unlogged
    }

    fn say(&self, said: &mut RouteSaid, line: String, unlogged: &mut String) {
        if said.unlogged == 0 && said.logged + line.len() <= STDERR_TAIL_BYTES {
            said.logged += line.len();
            let line: String = line
                .trim_end()
                .chars()
                .filter(|c| *c == '\t' || !c.is_control())
                .collect();
            if !line.is_empty() {
                tracing::info!(
                    target: "pie::driver",
                    route = %self.route,
                    request_id = %self.request,
                    "{line}"
                );
            }
        } else {
            said.unlogged += line.len();
            unlogged.push_str(&line);
        }
    }
}

impl Drop for RouteLog {
    /// Says the line left unended, then how much went unlogged.
    #[allow(
        clippy::disallowed_methods,
        reason = "a driver's log, said line by line; one torn by a panic is still said"
    )]
    fn drop(&mut self) {
        let mut said = std::mem::take(
            self.said
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let line = std::mem::take(&mut said.line);
        if !line.is_empty() {
            self.say(&mut said, line, &mut String::new());
        }
        if said.unlogged > 0 {
            tracing::warn!(
                target: "pie::driver",
                route = %self.route,
                request_id = %self.request,
                "{} more bytes of its stderr were past the {STDERR_TAIL_BYTES} a request logs, and \
                 were not logged (a trap's message carries the last of them)",
                said.unlogged
            );
        }
    }
}

#[derive(Clone)]
pub struct LogStream {
    process_id: ProcessId,
    is_stderr: bool,
    /// Whether it goes on to the process's client as its output events.
    forward: bool,
    tail: Option<StderrTail>,
    /// A route's driver's stderr: said in the worker log, and only what it
    /// leaves unlogged kept in `tail`.
    log: Option<Arc<RouteLog>>,
}

impl LogStream {
    pub fn new_stdout(process_id: ProcessId) -> Self {
        LogStream {
            process_id,
            is_stderr: false,
            forward: true,
            tail: None,
            log: None,
        }
    }

    /// Stderr into `tail`, and on to the client when `forward`.
    pub fn new_stderr(process_id: ProcessId, tail: StderrTail, forward: bool) -> Self {
        LogStream {
            process_id,
            is_stderr: true,
            forward,
            tail: Some(tail),
            log: None,
        }
    }

    /// A route's driver's stderr: into `log`, and what it leaves unlogged
    /// into `tail`, for a trap to say.
    pub fn new_route_stderr(process_id: ProcessId, tail: StderrTail, log: Arc<RouteLog>) -> Self {
        LogStream {
            process_id,
            is_stderr: true,
            forward: false,
            tail: Some(tail),
            log: Some(log),
        }
    }

    pub(crate) fn write_bytes(&self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let mut content = String::from_utf8_lossy(bytes).to_string();
        if let Some(log) = &self.log {
            content = log.write(&content);
        }
        if let Some(tail) = &self.tail
            && !content.is_empty()
        {
            tail.push(&content);
        }
        if !self.forward {
            return;
        }
        if self.is_stderr {
            process::stderr(self.process_id, content);
        } else {
            process::stdout(self.process_id, content);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl StdoutStream for LogStream {
    fn p2_stream(&self) -> Box<dyn OutputStream> {
        Box::new(self.clone())
    }
    fn async_stream(&self) -> Box<dyn AsyncWrite + Send + Sync> {
        Box::new(self.clone())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl IsTerminal for LogStream {
    fn is_terminal(&self) -> bool {
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl OutputStream for LogStream {
    fn write(&mut self, bytes: Bytes) -> StreamResult<()> {
        self.write_bytes(&bytes);
        Ok(())
    }

    fn flush(&mut self) -> StreamResult<()> {
        Ok(())
    }

    fn check_write(&mut self) -> StreamResult<usize> {
        Ok(1024 * 1024)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[async_trait]
impl Pollable for LogStream {
    async fn ready(&mut self) {}
}

#[cfg(not(target_arch = "wasm32"))]
impl AsyncWrite for LogStream {
    fn poll_write(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.write_bytes(buf);
        Poll::Ready(Ok(buf.len()))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_guest_panic_message_is_its_stderr_tail() {
        let tail = StderrTail::default();
        let err = LogStream::new_stderr(ProcessId::new_v4(), tail.clone(), false);
        assert_eq!(tail.said(), None, "nothing written: nothing said");
        // As std's panic hook writes it: the report, then its note.
        err.write_bytes(b"\nthread '<unnamed>' panicked at src/eta.rs:164:14:\n");
        err.write_bytes(
            b"stage seed: channel is poisoned: device memory can never hold this need\n",
        );
        err.write_bytes(b"note: run with `RUST_BACKTRACE=1` to display a backtrace\n");
        let said = tail.said().expect("the panic was written");
        assert!(said.starts_with("thread '<unnamed>' panicked at src/eta.rs:164:14:"));
        assert!(said.contains("channel is poisoned: device memory can never hold this need"));
    }

    #[test]
    fn a_long_stderr_keeps_its_last_whole_lines() {
        let tail = StderrTail::default();
        let err = LogStream::new_stderr(ProcessId::new_v4(), tail.clone(), false);
        for line in 0..STDERR_TAIL_BYTES {
            err.write_bytes(format!("line {line} é\n").as_bytes());
        }
        err.write_bytes(b"panicked: the last word\n");
        let said = tail.said().unwrap();
        assert!(said.len() <= STDERR_TAIL_BYTES);
        assert!(
            said.starts_with("line "),
            "starts on a whole line: {said:.40}"
        );
        assert!(said.ends_with("panicked: the last word"));
    }

    /// The worker log's lines while `said` runs, as its fmt layer writes them.
    fn logged(said: impl FnOnce()) -> Vec<String> {
        #[derive(Clone, Default)]
        struct Log(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Log {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let log = Log::default();
        let writer = log.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || writer.clone())
            .with_ansi(false)
            .without_time()
            .with_max_level(tracing::Level::INFO)
            .finish();
        tracing::subscriber::with_default(subscriber, said);
        let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        text.lines().map(str::to_string).collect()
    }

    /// A route's driver's stderr line reaches the worker log under its
    /// route and request, however its writes cut it, and a trap's tail
    /// holds none of what was logged.
    #[test]
    fn a_driver_line_is_logged_under_its_route_and_request() {
        let tail = StderrTail::default();
        let lines = logged(|| {
            let log = RouteLog::new("/v1/audio".into(), "r1".into());
            let err = LogStream::new_route_stderr(ProcessId::new_v4(), tail.clone(), log);
            err.write_bytes(b"speech: the clip was cut at ");
            err.write_bytes(b"12.5 s\nand an unended line");
            drop(err);
        });
        assert_eq!(lines.len(), 2, "{lines:?}");
        for (line, said) in lines
            .iter()
            .zip(["the clip was cut at 12.5 s", "an unended line"])
        {
            assert!(line.contains("route=/v1/audio"), "{line}");
            assert!(line.contains("request_id=r1"), "{line}");
            assert!(line.contains(said), "{line}");
        }
        assert_eq!(tail.said(), None, "logged once, not again in a trap");
    }

    /// A request logs at most what a trap's tail keeps of its stderr; past
    /// it, one line says how much went unlogged, and the tail keeps it.
    #[test]
    fn a_chatty_driver_logs_its_bound_then_what_it_dropped() {
        let tail = StderrTail::default();
        let line = "x".repeat(99) + "\n";
        let lines = logged(|| {
            let log = RouteLog::new("/r".into(), "r2".into());
            let err = LogStream::new_route_stderr(ProcessId::new_v4(), tail.clone(), log);
            for _ in 0..100 {
                err.write_bytes(line.as_bytes());
            }
            err.write_bytes(b"panicked: the last word\n");
        });
        let kept = STDERR_TAIL_BYTES / line.len();
        let (said, dropped) = lines.split_at(kept);
        assert!(
            said.iter()
                .all(|logged| logged.contains("x".repeat(99).as_str()))
        );
        let unlogged = 100 * line.len() - kept * line.len() + "panicked: the last word\n".len();
        assert_eq!(dropped.len(), 1, "{dropped:?}");
        assert!(
            dropped[0].contains(&format!("{unlogged} more bytes"))
                && dropped[0].contains("request_id=r2"),
            "{dropped:?}"
        );
        assert!(tail.said().unwrap().ends_with("panicked: the last word"));
    }

    /// Two requests writing at once each log their own lines, whole, under
    /// their own ids.
    #[test]
    fn two_requests_lines_do_not_mix() {
        let lines = logged(|| {
            let streams = ["a", "b"].map(|request| {
                let log = RouteLog::new("/r".into(), request.into());
                LogStream::new_route_stderr(ProcessId::new_v4(), StderrTail::default(), log)
            });
            for step in 0..3 {
                for (stream, request) in streams.iter().zip(["a", "b"]) {
                    stream.write_bytes(format!("from {request} ").as_bytes());
                }
                for (stream, request) in streams.iter().zip(["a", "b"]) {
                    stream.write_bytes(format!("line {step} of {request}\n").as_bytes());
                }
            }
        });
        assert_eq!(lines.len(), 6, "{lines:?}");
        for line in &lines {
            let request = if line.contains("request_id=a") {
                "a"
            } else {
                "b"
            };
            assert!(line.contains(&format!("from {request} line")), "{line}");
            assert!(line.contains(&format!("of {request} route=")), "{line}");
        }
    }
}
