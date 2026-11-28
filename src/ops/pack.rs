//! `pie pack`: offline `.star` -> `.piepack` AOT compiler and inspector (M8).

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};

use crate::ui::{Answer, Mark, Palette};

#[derive(Subcommand, Debug)]
pub enum PackCmd {
    /// Compile a `.star` kernel pack manifest offline into a BLAKE3-verified `.piepack`.
    Compile(CompileArgs),

    /// Decode and inspect a `.piepack` binary (zero Starlark runtime).
    Inspect(InspectArgs),
}

#[derive(Args, Debug)]
pub struct CompileArgs {
    /// Input `.star` kernel pack manifest path.
    pub input: PathBuf,

    /// Output `.piepack` file path.
    #[arg(short = 'o', long)]
    pub output: PathBuf,
}

#[derive(Args, Debug)]
pub struct InspectArgs {
    /// Input `.piepack` binary path.
    pub file: PathBuf,
}

#[derive(serde::Serialize)]
struct CompileReport {
    input: String,
    output: String,
    target: String,
    digest: String,
    bindings: usize,
    bytes: usize,
}

impl crate::ui::Report for CompileReport {
    fn render(&self, palette: &Palette) {
        println!(
            "{} compiled {} -> {} ({} binding(s), {} bytes, target={}, digest={})",
            Mark::Did.render(palette),
            self.input,
            self.output,
            self.bindings,
            self.bytes,
            self.target,
            self.digest,
        );
    }
}

#[derive(serde::Serialize)]
struct InspectBindingRow {
    id: u32,
    symbol: String,
    capability: String,
    ops: Vec<String>,
    payload: String,
}

#[derive(serde::Serialize)]
struct InspectReport {
    file: String,
    target: String,
    digest: String,
    bindings: Vec<InspectBindingRow>,
}

impl crate::ui::Report for InspectReport {
    fn render(&self, palette: &Palette) {
        println!(
            "{} {} (target={}, digest={}, {} binding(s))",
            Mark::Did.render(palette),
            self.file,
            self.target,
            self.digest,
            self.bindings.len(),
        );
        for b in &self.bindings {
            println!(
                "  [{}] {} ({}) ops=[{}] payload={}",
                b.id,
                b.symbol,
                b.capability,
                b.ops.join(" -> "),
                b.payload,
            );
        }
    }
}

pub fn run(cmd: PackCmd) -> Result<Answer> {
    match cmd {
        PackCmd::Compile(args) => {
            let (pack, bytes, digest) = poem::pack_star::compile_star_file(&args.input)?;
            if let Some(parent) = args.output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create output directory {}", parent.display())
                })?;
            }
            std::fs::write(&args.output, &bytes).with_context(|| {
                format!("failed to write .piepack to {}", args.output.display())
            })?;
            Ok(Answer::report(CompileReport {
                input: args.input.display().to_string(),
                output: args.output.display().to_string(),
                target: pack.target,
                digest: digest.to_hex(),
                bindings: pack.bindings.len(),
                bytes: bytes.len(),
            }))
        }
        PackCmd::Inspect(args) => {
            let bytes = std::fs::read(&args.file)
                .with_context(|| format!("failed to read {}", args.file.display()))?;
            let (pack, digest) = poem::Piepack::decode(&bytes)
                .map_err(|e| anyhow::anyhow!("failed to decode {}: {e}", args.file.display()))?;
            let bindings = pack
                .bindings
                .into_iter()
                .map(|b| {
                    let payload = match b.payload {
                        Some(poem::PackPayload::CudaRowBody { stem, passes, .. }) => {
                            format!("cuda_row_body(stem={stem}, passes={passes})")
                        }
                        Some(poem::PackPayload::BuiltinSymbol(sym)) => format!("builtin({sym})"),
                        None => "builtin(symbol)".to_string(),
                    };
                    InspectBindingRow {
                        id: b.id.0,
                        symbol: b.symbol,
                        capability: format!("{:?}", b.mode),
                        ops: b.op_signature,
                        payload,
                    }
                })
                .collect();
            Ok(Answer::report(InspectReport {
                file: args.file.display().to_string(),
                target: pack.target,
                digest: digest.to_hex(),
                bindings,
            }))
        }
    }
}
