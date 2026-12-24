use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use eta_ir::registry::Stage;
use eta_ir::validate::ValidateError;

/// Where in a guest's source a value was made: its file relative to its
/// crate (`inferlet/src/step/mod.rs`), never the path of the machine that
/// built it, which a message carrying it would hand a client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub file: &'static str,
    pub line: u32,
    pub col: u32,
}

impl Span {
    #[track_caller]
    pub fn here() -> Span {
        Span::of(core::panic::Location::caller())
    }
    /// `file:line`.
    pub fn at(&self) -> String {
        alloc::format!("{}:{}", self.file, self.line)
    }

    pub fn of(l: &'static core::panic::Location<'static>) -> Span {
        Span {
            file: crate_relative(l.file()),
            line: l.line(),
            col: l.column(),
        }
    }
}

/// `file` (a caller's, as the compiler spells it: from the workspace it
/// was built in, or absolute where its crate lies outside it) from its
/// crate's directory on: the component before its last `src`, and what
/// follows. A file under no `src` keeps its name alone.
fn crate_relative(file: &'static str) -> &'static str {
    let parts = |file: &'static str| file.rmatch_indices(['/', '\\']).map(|(at, _)| at);
    let src = file
        .match_indices("src")
        .filter(|&(at, _)| {
            (at == 0 || matches!(file.as_bytes()[at - 1], b'/' | b'\\'))
                && matches!(file.as_bytes().get(at + 3), Some(b'/' | b'\\'))
        })
        .map(|(at, _)| at)
        .last();
    match src {
        Some(at) => match parts(&file[..at.saturating_sub(1)]).next() {
            Some(sep) => &file[sep + 1..],
            None => file,
        },
        None => match parts(file).next() {
            Some(sep) => &file[sep + 1..],
            None => file,
        },
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module, reason = "beside what it tests")]
mod span_tests {
    /// A caller's file is named from its crate on, however it was built.
    #[test]
    fn a_span_names_its_file_from_its_crate_on() {
        for (built, named) in [
            (
                "/Users/someone/work/pie/crates/inferlet/src/step/mod.rs",
                "inferlet/src/step/mod.rs",
            ),
            (
                "/pie/crates/inferlet/src/step/mod.rs",
                "inferlet/src/step/mod.rs",
            ),
            ("crates/eta-dsl/src/channel.rs", "eta-dsl/src/channel.rs"),
            ("src/lib.rs", "src/lib.rs"),
            (
                "C:\\w\\pie\\drivers\\latent\\src\\lib.rs",
                "latent\\src\\lib.rs",
            ),
            ("/home/u/.cargo/registry/x-1.0/build.rs", "build.rs"),
        ] {
            assert_eq!(super::crate_relative(built), named, "{built}");
        }
        let here = super::Span::here();
        assert_eq!(here.file, "eta-dsl/src/error.rs");
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}:{}", self.file, self.line, self.col)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    Host,
    Stage(Stage),
    Descriptor,
}

impl fmt::Display for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Endpoint::Host => write!(f, "host"),
            Endpoint::Stage(k) => write!(f, "stage `{}`", k.name()),
            Endpoint::Descriptor => write!(f, "descriptor port"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TraceError {
    DoubleEndpoint {
        channel: Span,
        role: &'static str,
        first: (Endpoint, Span),
        second: (Endpoint, Span),
    },
    ReadinessConflict {
        channel: Span,
        detail: String,
        span: Span,
    },
    SinkMisplacement {
        sink: String,
        stage: Stage,
        span: Span,
    },
    Authoring {
        detail: String,
        span: Span,
    },
    Bind(ValidateError),
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TraceError::DoubleEndpoint {
                channel,
                role,
                first,
                second,
            } => write!(
                f,
                "channel {} has two {role} endpoints (SPSC): first {} at {}, second {} at {}",
                channel.at(),
                first.0,
                first.1,
                second.0,
                second.1
            ),
            TraceError::ReadinessConflict {
                channel,
                detail,
                span,
            } => {
                write!(
                    f,
                    "channel {} readiness conflict at {span}: {detail}",
                    channel.at()
                )
            }
            TraceError::SinkMisplacement { sink, stage, span } => write!(
                f,
                "sink `{sink}` misplaced in stage `{}` at {span}: it does not precede the point consuming its effect",
                stage.name()
            ),
            TraceError::Authoring { detail, span } => {
                write!(f, "{span}: {detail}")
            }
            TraceError::Bind(e) => write!(f, "bind failed: {e}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TraceErrors(pub Vec<TraceError>);

impl fmt::Display for TraceErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "trace failed with {} error(s):", self.0.len())?;
        for e in &self.0 {
            writeln!(f, "  - {e}")?;
        }
        Ok(())
    }
}

#[cfg(feature = "std")]
impl std::error::Error for TraceErrors {}
