//! Offline `.star` -> `.piepack` AOT compiler (Poem 3.0 Axiom 4.3, M8).
//!
//! Evaluates a Starlark kernel pack manifest declaring custom kernel bindings
//! (convex op-signature pattern, `ShapeStem` / CUDA row-skeleton source or
//! built-in alias, M5 typed `BindingAbi` row tokens, `SpecScalar` extractors,
//! `LayoutReq`, and `cost_us`) and emits a flat, BLAKE3-verified `.piepack`
//! binary that engines and `wasm32` load with zero Starlark runtime.

use std::path::Path;

use anyhow::{Context, Result, bail};
use poem_ir::{
    BindingAbi, LayoutReq, PackDigest, PackPayload, Piepack, RowSource, SpecExtract,
};
use serde::Deserialize;
use starlark::environment::{GlobalsBuilder, LibraryExtension, Module};
use starlark::eval::Evaluator;
use starlark::syntax::{AstModule, Dialect};

/// Starlark prelude injected into every `.star` pack manifest evaluation.
const PACK_PRELUDE: &str = r#"
BUCKET_ROWS = "bucket_rows"
DEVICE_WINDOW_PTR = "device_window_ptr"
HOST_LIVE_ROWS = "host_live_rows"
TENSOR_OR_SCALAR = "tensor_or_scalar"

LAYOUT_NATURAL = "natural"
LAYOUT_COL_MAJOR = "col_major"
LAYOUT_U4G64_TILED = "u4g64_tiled"
LAYOUT_DEVICE_RESIDENT = "device_resident"

def spec_f32(value):
    return {"kind": "const_f32", "value": float(value)}

def spec_eps(node_index):
    return {"kind": "node_eps", "node_index": int(node_index)}

def spec_scale(node_index):
    return {"kind": "node_scale", "node_index": int(node_index)}

def spec_plus_one(node_index):
    return {"kind": "node_plus_one", "node_index": int(node_index)}

def layout_req(input_index, layout):
    return [int(input_index), str(layout)]

def binding(
    symbol,
    ops,
    abi = None,
    cost_us = 1.0,
    layout_reqs = None,
    forbids_aliasing = True,
    unconditional = False,
    cuda_row_body = None,
    passes = 1,
    shares = False,
    stem = "",
    specs = None,
    ins = None,
    outs = None,
    builtin = None,
):
    return {
        "symbol": str(symbol),
        "ops": [str(op) for op in ops],
        "abi": list(abi) if abi != None else [BUCKET_ROWS, DEVICE_WINDOW_PTR],
        "cost_us": float(cost_us),
        "layout_reqs": list(layout_reqs) if layout_reqs != None else [],
        "forbids_aliasing": bool(forbids_aliasing),
        "unconditional": bool(unconditional),
        "cuda_row_body": cuda_row_body,
        "passes": int(passes),
        "shares": bool(shares),
        "stem": str(stem),
        "specs": list(specs) if specs != None else [],
        "ins": int(ins) if ins != None else None,
        "outs": int(outs) if outs != None else None,
        "builtin": builtin,
    }
"#;

#[derive(Debug, Deserialize)]
struct RawSpec {
    kind: String,
    #[serde(default)]
    value: Option<f32>,
    #[serde(default)]
    node_index: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct RawBinding {
    symbol: String,
    ops: Vec<String>,
    abi: Vec<String>,
    cost_us: f32,
    layout_reqs: Vec<(u8, String)>,
    forbids_aliasing: bool,
    unconditional: bool,
    cuda_row_body: Option<String>,
    passes: u32,
    shares: bool,
    stem: String,
    specs: Vec<RawSpec>,
    #[serde(default)]
    ins: Option<u32>,
    #[serde(default)]
    outs: Option<u32>,
    builtin: Option<String>,
}

fn parse_row_source(token: &str) -> Result<RowSource> {
    match token {
        "tensor_or_scalar" => Ok(RowSource::TensorOrScalar),
        "bucket_rows" => Ok(RowSource::BucketRows),
        "device_window_ptr" => Ok(RowSource::DeviceWindowPtr),
        "host_live_rows" => Ok(RowSource::HostLiveRows),
        other => bail!("unknown ABI row token {other:?} in .star pack manifest"),
    }
}

fn parse_layout_req(token: &str) -> Result<LayoutReq> {
    match token {
        "natural" => Ok(LayoutReq::Natural),
        "col_major" => Ok(LayoutReq::ColMajor),
        "u4g64_tiled" => Ok(LayoutReq::U4g64Tiled),
        "device_resident" => Ok(LayoutReq::DeviceResident),
        other => bail!("unknown LayoutReq {other:?} in .star pack manifest"),
    }
}

fn parse_spec(raw: RawSpec) -> Result<SpecExtract> {
    match raw.kind.as_str() {
        "const_f32" => Ok(SpecExtract::ConstF32(
            raw.value
                .ok_or_else(|| anyhow::anyhow!("spec_f32 missing `value`"))?,
        )),
        "node_eps" => Ok(SpecExtract::NodeEps(
            raw.node_index
                .ok_or_else(|| anyhow::anyhow!("spec_eps missing `node_index`"))?,
        )),
        "node_scale" => Ok(SpecExtract::NodeScale(
            raw.node_index
                .ok_or_else(|| anyhow::anyhow!("spec_scale missing `node_index`"))?,
        )),
        "node_plus_one" => Ok(SpecExtract::NodePlusOne(
            raw.node_index
                .ok_or_else(|| anyhow::anyhow!("spec_plus_one missing `node_index`"))?,
        )),
        other => bail!("unknown spec extractor {other:?}"),
    }
}

/// Evaluates a `.star` kernel pack manifest and compiles it AOT into a flat,
/// BLAKE3-verified `.piepack` binary.
pub fn compile_star_pack(
    filename: &str,
    source: &str,
) -> Result<(Piepack, Vec<u8>, PackDigest)> {
    let globals = GlobalsBuilder::extended_by(&[
        LibraryExtension::StructType,
        LibraryExtension::Map,
        LibraryExtension::Filter,
        LibraryExtension::Json,
    ])
    .build();
    let (target, bindings_json) = Module::with_temp_heap(|module| -> Result<(String, String)> {
        {
            let mut eval = Evaluator::new(&module);
            let prelude_ast = AstModule::parse(
                "piepack_prelude.star",
                PACK_PRELUDE.to_owned(),
                &Dialect::Standard,
            )
            .map_err(|e| anyhow::anyhow!("internal pack prelude parse failed: {e}"))?;
            eval.eval_module(prelude_ast, &globals)
                .map_err(|e| anyhow::anyhow!("internal pack prelude eval failed: {e}"))?;

            let ast = AstModule::parse(filename, source.to_owned(), &Dialect::Standard)
                .map_err(|e| anyhow::anyhow!("{filename}: Starlark parse failed: {e}"))?;
            eval.eval_module(ast, &globals)
                .map_err(|e| anyhow::anyhow!("{filename}: Starlark eval failed: {e}"))?;
        }

        let target = match module.get("TARGET") {
            Some(v) => v
                .unpack_str()
                .ok_or_else(|| anyhow::anyhow!("{filename}: TARGET must be a string"))?
                .to_owned(),
            None => "cuda".to_owned(),
        };

        let bindings_val = module.get("BINDINGS").ok_or_else(|| {
            anyhow::anyhow!("{filename}: pack manifest must define top-level `BINDINGS = [...]`")
        })?;
        let bindings_json = bindings_val
            .to_json()
            .map_err(|e| anyhow::anyhow!("{filename}: failed to serialize BINDINGS: {e}"))?;
        Ok((target, bindings_json))
    })?;
    let raw_bindings: Vec<RawBinding> = serde_json::from_str(&bindings_json)
        .with_context(|| format!("{filename}: invalid BINDINGS entry"))?;

    let mut pack = Piepack::new(target);
    for raw in raw_bindings {
        if raw.symbol.is_empty() {
            bail!("{filename}: binding symbol must be non-empty");
        }
        if raw.ops.is_empty() {
            bail!("{filename}: binding {:?} must declare non-empty `ops`", raw.symbol);
        }
        let abi_params: Vec<RowSource> = raw
            .abi
            .iter()
            .map(|t| parse_row_source(t))
            .collect::<Result<_>>()?;
        let abi = BindingAbi::from_params(abi_params);
        let layout_reqs: Vec<(u8, LayoutReq)> = raw
            .layout_reqs
            .iter()
            .map(|(idx, tok)| Ok((*idx, parse_layout_req(tok)?)))
            .collect::<Result<_>>()?;
        let specs: Vec<SpecExtract> = raw
            .specs
            .into_iter()
            .map(parse_spec)
            .collect::<Result<_>>()?;

        let payload = match (raw.cuda_row_body, raw.builtin) {
            (Some(_), Some(_)) => bail!(
                "{filename}: binding {:?} cannot set both `cuda_row_body` and `builtin`",
                raw.symbol
            ),
            (Some(source), None) => Some(PackPayload::CudaRowBody {
                source,
                passes: raw.passes.max(1),
                shares: raw.shares,
                stem: if raw.stem.is_empty() {
                    raw.symbol.clone()
                } else {
                    raw.stem
                },
                specs,
                arity: raw.ins.zip(raw.outs),
            }),
            (None, Some(sym)) => Some(PackPayload::BuiltinSymbol(sym)),
            (None, None) => None,
        };

        let _ = pack.push_binding_with_payload(
            raw.symbol,
            abi,
            raw.cost_us,
            layout_reqs,
            raw.ops,
            raw.forbids_aliasing,
            raw.unconditional,
            payload,
        );
    }

    let (bytes, digest) = pack
        .encode()
        .map_err(|e| anyhow::anyhow!("{filename}: piepack encode failed: {e}"))?;
    Ok((pack, bytes, digest))
}

/// Reads a `.star` file from disk and compiles it AOT into a `.piepack`.
pub fn compile_star_file(path: &Path) -> Result<(Piepack, Vec<u8>, PackDigest)> {
    let source = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read .star manifest {}", path.display()))?;
    compile_star_pack(&path.display().to_string(), &source)
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::ExecCapability;

    #[test]
    fn star_manifest_compiles_to_piepack_with_m5_capability_inference() {
        let star = r#"
TARGET = "cuda-sm89"

BINDINGS = [
    binding(
        symbol = "custom.star_residual_rmsnorm",
        ops = ["elemwise.residual_add", "elemwise.rmsnorm"],
        abi = [TENSOR_OR_SCALAR, BUCKET_ROWS, DEVICE_WINDOW_PTR],
        cost_us = 0.75,
        layout_reqs = [layout_req(2, LAYOUT_NATURAL)],
        forbids_aliasing = True,
        passes = 2,
        shares = False,
        stem = "star_res_norm_v1",
        specs = [spec_eps(1)],
        cuda_row_body = "struct Body { unsigned spec[1]; };",
    ),
    binding(
        symbol = "custom.star_eager_op",
        ops = ["elemwise.act"],
        abi = [HOST_LIVE_ROWS],
        cost_us = 0.5,
        builtin = "fused.act",
    ),
]
"#;
        let (pack, bytes, digest) =
            compile_star_pack("test_pack.star", star).expect("compiles .star");
        assert_eq!(pack.target, "cuda-sm89");
        assert_eq!(pack.bindings.len(), 2);
        assert_eq!(pack.bindings[0].mode, ExecCapability::CaptureSafe);
        assert_eq!(pack.bindings[1].mode, ExecCapability::EagerOnly);

        // Zero-Starlark decode path (identical to wasm32 / engine shard loader).
        let (decoded, decoded_digest) = Piepack::decode(&bytes).expect("decodes .piepack");
        assert_eq!(decoded, pack);
        assert_eq!(decoded_digest, digest);
        assert!(matches!(
            decoded.bindings[0].payload,
            Some(PackPayload::CudaRowBody { passes: 2, .. })
        ));
        assert_eq!(
            decoded.bindings[1].payload,
            Some(PackPayload::BuiltinSymbol("fused.act".to_string()))
        );
    }
}
