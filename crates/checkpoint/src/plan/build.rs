use std::collections::{BTreeSet, HashMap, HashSet};

use crate::contract::compile::{CopyList, GatherList, Leaf, Lowering, compile};
use crate::contract::infer::{Resolver, operand_types, repack_spec};
use crate::contract::{
    BiasBy, Expr, ModelContract, Partition, ScaleFactor, TensorContract, TensorType, Visibility,
};
use crate::error::{Error, OrOverflow, Result};
use crate::extent::{Extent, Rect};
use crate::file::{Metadata, RawTensor, Sources};
use crate::plan::geometry::{
    full_dest_extent, repack_stage_bytes, storage_extent_for_shape, strided_physical_source_bytes,
};
use crate::plan::{
    BufferDecl, CheckpointFileDecl, CodedSpec, DestExtent, GatherSpec, LoadPlan, QuantAttachment,
    SourceExtent, SourceTensorDecl, StorageInstr, StorageTarget, SumSpec, TileMapKind, TileSpec,
    TransformSpec,
};
use crate::types::{
    BufferId, DType, Encoding, InstrId, QuantGranularity, QuantScheme, RepackSpec, ScaleForm,
    TensorDecl, TensorId, encoding_dense_element_bytes, encoding_nbytes, rectangle,
};

/// The runs a copy list may hold: an NVFP4 bank's row tensor scales are one
/// run a row (a 512-expert down bank holds 1.3M of them).
const MAX_RUNS: usize = 1 << 22;

/// The runs one slice of a computed buffer may move in: each is a view and a
/// copy of its own. A bank's halves joined hold one an expert.
const COMPUTED_RUNS: i64 = 1 << 12;

pub fn build(
    metadata: &Metadata,
    contract: &ModelContract,
    target: StorageTarget,
) -> Result<LoadPlan> {
    build_instance(metadata, contract, target, None)
}

pub fn build_instance(
    metadata: &Metadata,
    contract: &ModelContract,
    target: StorageTarget,
    instance: Option<u32>,
) -> Result<LoadPlan> {
    let sources = Sources::new(metadata).stating(&contract.factors);
    let partition = Partition::new(target.tp_rank, target.tp_size);
    let resolver = Resolver::new(&sources, partition).for_expert_rank(target.ep_rank);
    let resolver = match instance {
        Some(index) => resolver.for_instance(index),
        None => resolver,
    };
    let mut builder = Builder {
        sources: &sources,
        program: LoadPlan::empty(target),
        resolver,
        values: HashMap::new(),
        finalized: HashSet::new(),
        alignment: contract.alignment.max(1),
        next_buffer: 0,
        next_instr: 0,
        next_generated_tensor: contract.tensors.len() as u32,
        tensor_at: HashMap::new(),
        views: HashMap::new(),
        codes: HashMap::new(),
        unscaled: HashMap::new(),
        scaled: HashMap::new(),
        planes: HashMap::new(),
        read: (contract.tensors.iter())
            .flat_map(|tensor| tensor.expr.sources())
            .map(str::to_string)
            .collect(),
    };
    builder.program.files = metadata
        .files
        .iter()
        .map(|file| CheckpointFileDecl {
            id: file.id,
            path: file.path.clone(),
            size_bytes: file.size_bytes,
            format: file.format,
        })
        .collect();
    builder.program.sources = metadata
        .tensors
        .iter()
        .map(|tensor| SourceTensorDecl {
            id: tensor.id,
            name: tensor.name.clone(),
            file_id: tensor.file_id,
            file_offset: tensor.file_offset,
            span_bytes: tensor.span_bytes,
            shape: tensor.shape.clone(),
            encoding: tensor.encoding.clone(),
        })
        .collect();

    let mut declared_at: HashMap<&str, TensorId> = HashMap::new();
    for (index, tensor) in contract.tensors.iter().enumerate() {
        if builder.values.contains_key(&tensor.name) {
            return Err(Error::Contract(format!(
                "the contract declares '{}' twice",
                tensor.name
            )));
        }
        builder.tensor(tensor, TensorId(index as u32))?;
        declared_at.insert(tensor.name.as_str(), TensorId(index as u32));
    }

    for (index, tensor) in contract.tensors.iter().enumerate() {
        let Some(scales) = &tensor.scales else {
            continue;
        };
        let Some(&of) = declared_at.get(scales.of.as_str()) else {
            return Err(Error::Contract(format!(
                "'{}' holds the scales for '{}', which the contract does not declare",
                tensor.name, scales.of
            )));
        };
        if builder.program.attachments.iter().any(|a| a.tensor == of) {
            return Err(Error::Contract(format!(
                "'{}' holds the scales for '{}', which already has scales; a weight the \
                 loader quantizes gets the scales the loader writes, so the contract must \
                 not name a second set",
                tensor.name, scales.of
            )));
        }
        builder.program.attachments.push(QuantAttachment {
            tensor: of,
            scale_tensor: TensorId(index as u32),
            zero_point_tensor: None,
            granularity: scales.granularity,
            group_size: scales.group_size,
            channel_axis: scales.channel_axis,
            scale_form: scales.form,
        });
    }
    for tensor in &contract.tensors {
        let Some(of) = &tensor.zero_points else {
            continue;
        };
        let Some(&of_id) = declared_at.get(of.as_str()) else {
            return Err(Error::Contract(format!(
                "'{}' holds the zero points for '{of}', which the contract does not declare",
                tensor.name
            )));
        };
        let index = contract
            .tensors
            .iter()
            .position(|entry| entry.name == tensor.name)
            .expect("an entry of the list being walked");
        let Some(attachment) = builder
            .program
            .attachments
            .iter_mut()
            .find(|a| a.tensor == of_id)
        else {
            return Err(Error::Contract(format!(
                "'{}' holds the zero points for '{of}', which declares no scales; an \
                 affine weight is `code * scale + zero` and a contract that names one \
                 companion without the other describes a tensor no kernel reads",
                tensor.name
            )));
        };
        if attachment.zero_point_tensor.is_some() {
            return Err(Error::Contract(format!(
                "'{}' holds the zero points for '{of}', which already has them",
                tensor.name
            )));
        }
        attachment.zero_point_tensor = Some(TensorId(index as u32));
    }
    Ok(builder.program)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Declared,
    Operand,
}

#[derive(Clone, Debug)]
pub(crate) enum Value {
    Source(SourceView),
    Buffer(BufferId),
}

#[derive(Clone, Debug)]
pub(crate) struct SourceView {
    pub tensor_id: TensorId,
    pub shape: Vec<i64>,
    pub encoding: Encoding,
    pub offset_bytes: u64,
    pub stride: Extent,
}

struct Builder<'a> {
    sources: &'a Sources<'a>,
    program: LoadPlan,
    resolver: Resolver<'a>,
    values: HashMap<String, Value>,
    finalized: HashSet<String>,
    alignment: u32,
    next_buffer: u32,
    next_instr: u32,
    next_generated_tensor: u32,
    tensor_at: HashMap<TensorId, usize>,
    /// Of each buffer that is a view, the buffer it windows and where.
    views: HashMap<BufferId, (BufferId, u64)>,
    /// The checkpoint's FP8 planes each tensor holding e4m3 codes is laid of.
    codes: HashMap<String, BTreeSet<String>>,
    /// The checkpoint's FP8 planes whose codes a tensor holds the bare values
    /// of, no factor having scaled them.
    unscaled: HashMap<String, BTreeSet<String>>,
    /// The factors a tensor's values were read under, a cast of FP8 codes
    /// taking those beside them.
    scaled: HashMap<String, BTreeSet<String>>,
    /// The checkpoint's tensors each tensor is computed of.
    planes: HashMap<String, BTreeSet<String>>,
    /// The checkpoint's tensors the contract reads.
    read: HashSet<String>,
}

impl Builder<'_> {
    fn tensor(&mut self, contract: &TensorContract, id: TensorId) -> Result<()> {
        self.build_tensor(contract, id)
            .map_err(|err| annotate(err, &contract.name))
    }

    fn build_tensor(&mut self, contract: &TensorContract, id: TensorId) -> Result<()> {
        self.check_declared_shape(contract)?;
        let expr = self
            .resolver
            .specialize(contract.expr.clone(), &contract.name)?;
        let ty = self.resolver.infer(&expr, &contract.name)?;
        let decl = TensorDecl {
            id,
            name: contract.name.clone(),
            shape: ty.shape.clone(),
            encoding: ty.encoding.clone(),
            alignment: self.alignment,
            visibility: contract.visibility,
        };

        // Values of FP8 codes no factor has scaled yet: those of the tensors it
        // is computed of, unless it scales them itself.
        let mut bare = match &expr {
            Expr::Scale {
                factor: ScaleFactor::PerBlock { .. },
                ..
            }
            | Expr::Coded { .. } => BTreeSet::new(),
            Expr::Bias { src, .. } => self.held(&self.unscaled, src),
            of => self.held(&self.unscaled, of),
        };

        let under = self.factors_under(&expr);
        if let Expr::Scale {
            src,
            factor: ScaleFactor::PerBlock { by },
        } = &expr
            && let Some(factors) =
                (self.factors_under(src).iter()).find(|factors| self.of(by).contains(*factors))
        {
            return Err(Error::Contract(format!(
                "it scales by `{factors}` values a cast already read under it, as the factors \
                 of the FP8 codes: scaled twice"
            )));
        }
        self.scaled.insert(contract.name.clone(), under);
        self.planes.insert(contract.name.clone(), self.of(&expr));

        let (value, decl) = match &expr {
            Expr::Repack { src, layout, to } => {
                let operand = self.resolver.infer(src, &contract.name)?;
                let spec = repack_spec(&operand, *layout, to)?;
                let (payload, _) = self.operand_bytes(src, &decl)?;
                let value = self.repack(payload, spec, &decl)?;
                (value, decl)
            }
            Expr::Scale { src, factor } => {
                let (payload, elements) = self.operand_bytes(src, &decl)?;
                let (spec, extra) = match factor {
                    ScaleFactor::Uniform(bits) => (
                        TransformSpec {
                            scale_factor_bits: *bits,
                            ..TransformSpec::default()
                        },
                        Vec::new(),
                    ),
                    ScaleFactor::PerBlock { by } => {
                        let operand = self.resolver.infer(src, &contract.name)?;
                        let factor_ty = self.resolver.infer(by, &contract.name)?;
                        let blocks = block_sizes(&operand.shape, &factor_ty.shape)?;
                        let factors = self.scale_factors(by, &contract.name)?;
                        (
                            TransformSpec {
                                scale_blocks: blocks,
                                from: source_scheme(&elements),
                                ..TransformSpec::default()
                            },
                            vec![factors],
                        )
                    }
                };
                let value = self.transform_with(payload, &decl, TileMapKind::Scale, extra, spec)?;
                (value, decl)
            }
            Expr::Bias { src, by } => {
                let (payload, _) = self.operand_bytes(src, &decl)?;
                let (spec, extra) = match by {
                    BiasBy::Uniform(bits) => (
                        TransformSpec {
                            bias_bits: *bits,
                            ..TransformSpec::default()
                        },
                        Vec::new(),
                    ),
                    BiasBy::PerBlock { by } => {
                        let operand = self.resolver.infer(src, &contract.name)?;
                        let addend_ty = self.resolver.infer(by, &contract.name)?;
                        let blocks = block_sizes(&operand.shape, &addend_ty.shape)?;
                        let addends = self.scale_factors(by, &contract.name)?;
                        (
                            TransformSpec {
                                scale_blocks: blocks,
                                ..TransformSpec::default()
                            },
                            vec![addends],
                        )
                    }
                };
                let value = self.transform_with(payload, &decl, TileMapKind::Bias, extra, spec)?;
                (value, decl)
            }
            Expr::Unary { src, op } => {
                let (payload, _) = self.operand_bytes(src, &decl)?;
                let spec = TransformSpec {
                    unary: Some(*op),
                    ..TransformSpec::default()
                };
                let value =
                    self.transform_with(payload, &decl, TileMapKind::Unary, Vec::new(), spec)?;
                (value, decl)
            }
            Expr::Sum { src, axes } => {
                let operand = self.resolver.infer(src, &contract.name)?;
                let (payload, _) = self.operand_bytes(src, &decl)?;
                let spec = TransformSpec {
                    sum: Some(Box::new(SumSpec {
                        shape: operand.shape,
                        axes: axes.clone(),
                    })),
                    ..TransformSpec::default()
                };
                let value =
                    self.transform_with(payload, &decl, TileMapKind::Sum, Vec::new(), spec)?;
                (value, decl)
            }
            Expr::Coded { src, by, code, to } => {
                let planes = operand_types(src, by, |e| self.resolver.infer(e, &contract.name))?;
                let (payload, _) = self.operand_bytes(src, &decl)?;
                let by = (by.iter())
                    .map(|plane| self.scale_factors(plane, &contract.name))
                    .collect::<Result<_>>()?;
                let spec = TransformSpec {
                    coded: Some(Box::new(CodedSpec {
                        code: code.as_ref().clone(),
                        planes,
                        to: to.clone(),
                    })),
                    ..TransformSpec::default()
                };
                let value = self.transform_with(payload, &decl, TileMapKind::Coded, by, spec)?;
                (value, decl)
            }
            Expr::Cast { src, to, chunks } => {
                let operand = TensorDecl {
                    encoding: self.resolver.infer(src, &contract.name)?.encoding,
                    ..decl
                };
                match (src.as_ref(), &operand.encoding, to) {
                    (Expr::Concat { axis, parts }, Encoding::Raw(_), Encoding::Quant(target))
                        if axis.0 == 0 && operand.shape.len() > 1 && *chunks == 0 =>
                    {
                        let scheme = target.scheme;
                        let out = TensorDecl {
                            encoding: to.clone(),
                            ..operand
                        };
                        (self.encode_joined(parts, &out, scheme, &mut bare)?, out)
                    }
                    _ => {
                        let (value, _) = self.operand_bytes(src, &operand)?;
                        bare.extend(self.bare_codes(src, &operand, &value, to)?);
                        self.convert(value, operand, to, *chunks)?
                    }
                }
            }
            Expr::Const { .. } => {
                return Err(Error::Internal(
                    "Const reached plan building; plan::compile reads a constant as \
                     the source tensor it mounts"
                        .to_string(),
                ));
            }
            Expr::Src(_)
            | Expr::Out(_)
            | Expr::Fill { .. }
            | Expr::Slice { .. }
            | Expr::Stride { .. }
            | Expr::Gather { .. }
            | Expr::Concat { .. }
            | Expr::Transmute { .. }
            | Expr::Shard { .. }
            | Expr::Experts { .. }
            | Expr::SrcIndexed(_)
            | Expr::Select { .. } => (self.affine(&expr, &decl)?, decl),
        };

        check_declared_encoding(contract, &decl)?;
        if !bare.is_empty() {
            if contract.visibility == Visibility::Public {
                if (bare.iter()).any(|codes| self.factors_beside(codes).is_some()) {
                    return Err(self.unscaled_codes(&bare));
                }
                self.program.float8.push(contract.name.clone());
            } else {
                self.unscaled.insert(contract.name.clone(), bare);
            }
        }
        if decl.encoding == Encoding::Raw(DType::E4m3) {
            let mut codes = self.held(&self.codes, &expr);
            codes.extend(expr.sources().into_iter().map(str::to_string));
            self.codes.insert(contract.name.clone(), codes);
        }

        let realized = TensorDecl {
            alignment: self.alignment,
            visibility: Visibility::Public,
            ..decl
        };
        self.resolver.publish(
            &contract.name,
            TensorType {
                shape: realized.shape.clone(),
                encoding: realized.encoding.clone(),
            },
        );
        let value = self.realize(value, &realized, contract.visibility)?;
        self.values.insert(contract.name.clone(), value);
        Ok(())
    }

    /// The checkpoint's tensors `expr` is computed of.
    fn of(&self, expr: &Expr) -> BTreeSet<String> {
        let mut planes = self.held(&self.planes, expr);
        planes.extend(expr.sources().into_iter().map(str::to_string));
        planes
    }

    /// The factors the values of `expr` were read under: those of the tensors
    /// it is computed of, and of the FP8 planes it casts itself.
    fn factors_under(&self, expr: &Expr) -> BTreeSet<String> {
        let mut under = self.held(&self.scaled, expr);
        if let Expr::Cast { src, .. } = expr {
            let named = (src.sources().into_iter())
                .filter_map(|codes| self.sources.fp8_block_scale(self.sources.by_name(codes)?));
            under.extend(named.map(|factors| factors.name.clone()));
        }
        under
    }

    /// What `of` holds of the tensors `expr` is computed of.
    fn held(&self, of: &HashMap<String, BTreeSet<String>>, expr: &Expr) -> BTreeSet<String> {
        (expr.outputs().into_iter())
            .filter_map(|name| of.get(name))
            .flatten()
            .cloned()
            .collect()
    }

    /// The checkpoint's FP8 planes `src` reads the codes of that a cast of it,
    /// lowered to `value`, to `to` takes at their bare values: the factors
    /// beside a plane are read by a cast of the plane as it is stored, or of a
    /// run of its rows or columns, and not by one of codes gathered or joined
    /// first.
    fn bare_codes(
        &self,
        src: &Expr,
        operand: &TensorDecl,
        value: &Value,
        to: &Encoding,
    ) -> Result<BTreeSet<String>> {
        let codes = Encoding::Raw(DType::E4m3);
        if operand.encoding != codes || *to == codes {
            return Ok(BTreeSet::new());
        }
        if let Value::Source(view) = value {
            let raw = self.raw(view.tensor_id)?;
            if self.sources.fp8_block_scale(raw).is_some() && reads_rows_as_stored(raw, view) {
                return Ok(BTreeSet::new());
            }
        }
        let mut read = self.held(&self.codes, src);
        read.extend(src.sources().into_iter().map(str::to_string));
        Ok(read)
    }

    /// The factors the FP8 plane `codes` is stored beside: those the contract
    /// or its object's type names, else a tensor of the weight's own that is
    /// called a scale and that the contract reads nothing of.
    fn factors_beside(&self, codes: &str) -> Option<&str> {
        let named = (self.sources.by_name(codes)).and_then(|raw| self.sources.fp8_block_scale(raw));
        if let Some(named) = named {
            return Some(&named.name);
        }
        let unread = (self.sources.metadata().tensors.iter())
            .map(|tensor| tensor.name.as_str())
            .filter(|name| !self.read.contains(*name));
        crate::file::scale_beside(unread, codes)
    }

    /// The refusal of a tensor holding the values of `bare`, FP8 planes no
    /// factor has scaled.
    fn unscaled_codes(&self, bare: &BTreeSet<String>) -> Error {
        let each: Vec<String> = (bare.iter())
            .filter_map(|codes| {
                let factors = self.factors_beside(codes)?;
                Some(format!("`{codes}`, stored beside `{factors}`"))
            })
            .collect();
        Error::Contract(format!(
            "it reads FP8 codes without the factors that scale them: {}. A cast reads a plane's \
             factors where it reads the plane as it is stored, or a run of it: dequantize the \
             plane first, then gather or join its values",
            each.join(", ")
        ))
    }

    fn check_declared_shape(&mut self, contract: &TensorContract) -> Result<()> {
        if let Some((axis, expected_legs)) = &contract.composite_axis {
            let actual_legs =
                self.resolver
                    .infer_composite_legs(&contract.expr, *axis, &contract.name)?;
            if actual_legs != *expected_legs {
                return Err(Error::Contract(format!(
                    "axis {} declares composite sum-axis type {:?} but expression yields {:?}; \
                     each leg of a composite axis must be sharded with its own replication factor prior to Concat",
                    axis.0, expected_legs, actual_legs
                )));
            }
        }
        let Some(declared) = &contract.shape else {
            return Ok(());
        };
        let claimed = self
            .resolver
            .infer_whole(&contract.expr, &contract.name)?
            .shape;
        if claimed != *declared {
            // Codes packed several an element, read at their bare elements.
            let packed = contract.expr.sources().into_iter().find_map(|codes| {
                let raw = self.sources.by_name(codes)?;
                let element = Encoding::Raw(DType::U8) == raw.encoding
                    || Encoding::Raw(DType::U32) == raw.encoding;
                Some((codes, element.then(|| self.factors_beside(codes))??))
            });
            if let Some((codes, scale)) = packed {
                return Err(Error::Contract(format!(
                    "it reads the packed codes `{codes}`, stored beside `{scale}`, which \
                     nothing scales them by: {claimed:?} elements for {declared:?} values"
                )));
            }
            return Err(Error::Contract(format!(
                "declares shape {declared:?} but its expression yields {claimed:?}"
            )));
        }
        Ok(())
    }

    fn affine(&mut self, expr: &Expr, decl: &TensorDecl) -> Result<Value> {
        // A copy list moves a computed buffer only whole; a gather over one
        // is a permutation of it, however few runs it makes, read back at
        // any shape (a permute is a gather of the buffer flattened).
        fn unshaped(mut e: &Expr) -> &Expr {
            while let Expr::Transmute { src, .. } = e {
                e = src;
            }
            e
        }
        let max_runs = match unshaped(expr) {
            Expr::Gather { src, .. } if matches!(unshaped(src), Expr::Out(_)) => 0,
            _ => MAX_RUNS,
        };
        let lowering = compile(expr, self.resolver.checked(), max_runs)?;
        self.emit(&lowering, decl, Role::Declared)
    }

    fn emit(&mut self, lowering: &Lowering, decl: &TensorDecl, role: Role) -> Result<Value> {
        match lowering {
            Lowering::Copy(copies) => self.copies(copies, decl, role),
            Lowering::Gather(gather) => self.gather(gather, decl),
        }
    }

    fn gather(&mut self, gather: &GatherList, decl: &TensorDecl) -> Result<Value> {
        let geometry = gather.byte_geometry(&decl.encoding)?;
        let output_bytes = encoding_nbytes(&decl.shape, &decl.encoding)
            .or_overflow(format!("'{}' size overflow", decl.name))?;
        let spec = GatherSpec {
            indices: gather.indices.clone(),
            block_bytes: geometry.block_bytes,
            rows: geometry.rows,
            src_row_bytes: geometry.src_row_bytes,
        };
        let source = match self.leaf(gather.leaves.as_slice(), gather.leaf)? {
            Value::Source(source) => source,
            Value::Buffer(buffer) => {
                let out = self.allocate(decl, true)?;
                self.tile_map(
                    TileMapKind::Gather,
                    None,
                    Some(DestExtent {
                        buffer: out,
                        offset: 0,
                        stride: storage_extent_for_shape(&decl.shape, &decl.encoding)?,
                    }),
                    vec![buffer],
                    vec![out],
                    TransformSpec {
                        gather: Some(spec),
                        ..TransformSpec::default()
                    },
                );
                return Ok(Value::Buffer(out));
            }
        };
        let raw = self.raw(source.tensor_id)?;
        let (file_id, tensor_id, base) = (raw.file_id, raw.id, raw.file_offset);
        let file_offset = base
            .checked_add(source.offset_bytes)
            .and_then(|at| at.checked_add(geometry.start_bytes))
            .or_overflow("gather source file offset")?;
        let source_bytes = geometry.source_bytes();
        let dtype = source.encoding.dtype();

        let out = self.allocate(decl, true)?;
        let instr = self.next_instr();
        self.program.instrs.push(StorageInstr::GatherWrite {
            id: instr,
            source: SourceExtent {
                file_id,
                tensor_id,
                file_offset,
                span_bytes: source_bytes,
                stride: Extent::byte_run(source_bytes),
                dtype,
            },
            dest: DestExtent {
                buffer: out,
                offset: 0,
                stride: Extent::byte_run(output_bytes),
            },
            gather: spec,
        });
        self.program.schedule.push(instr);
        Ok(Value::Buffer(out))
    }

    fn copies(&mut self, lowering: &CopyList, decl: &TensorDecl, role: Role) -> Result<Value> {
        let output_bytes = encoding_nbytes(&decl.shape, &decl.encoding)
            .or_overflow(format!("'{}' size overflow", decl.name))?;
        let rects = lowering.byte_pieces(&decl.encoding)?;

        if lowering.cost() == 1
            && let [rect] = rects.as_slice()
            && !lowering.needs_zero_fill()
            && rect.dst_offset == 0
            && rect.bytes() == output_bytes
        {
            match self.leaf(lowering.leaves.as_slice(), rect.leaf)? {
                Value::Source(source) if source_is_dense(&source)? => {
                    let (stride, _) = rect.split()?;
                    return Ok(Value::Source(SourceView {
                        tensor_id: source.tensor_id,
                        shape: decl.shape.clone(),
                        encoding: decl.encoding.clone(),
                        offset_bytes: source
                            .offset_bytes
                            .checked_add(rect.src_offset)
                            .or_overflow("source view offset")?,
                        stride,
                    }));
                }
                Value::Buffer(buffer) if rect.is_byte_run() => {
                    // A view of a view is a view of the buffer it windows.
                    let (input, offset) = self.backing(buffer, rect.src_offset)?;
                    let out = self.view_buffer(decl, role == Role::Declared);
                    let stride = storage_extent_for_shape(&decl.shape, &decl.encoding)?;
                    self.create_view(input, out, offset, stride);
                    return Ok(Value::Buffer(out));
                }
                _ => {}
            }
        }

        let out = self.allocate(decl, true)?;
        if lowering.needs_zero_fill() {
            let instr = self.next_instr();
            self.program.instrs.push(StorageInstr::Fill {
                id: instr,
                buffer: out,
            });
            self.program.schedule.push(instr);
        }
        for rect in &rects {
            match self.leaf(lowering.leaves.as_slice(), rect.leaf)? {
                Value::Source(source) => {
                    let raw = self.raw(source.tensor_id)?;
                    let (file_id, tensor_id, base) = (raw.file_id, raw.id, raw.file_offset);
                    let (src_stride, dst_stride) = rect.split()?;
                    let file_offset = base
                        .checked_add(source.offset_bytes)
                        .and_then(|at| at.checked_add(rect.src_offset))
                        .or_overflow("source extent file offset")?;
                    let instr = self.next_instr();
                    self.program.instrs.push(StorageInstr::ExtentWrite {
                        id: instr,
                        source: SourceExtent {
                            file_id,
                            tensor_id,
                            file_offset,
                            span_bytes: rect.bytes(),
                            stride: src_stride,
                            dtype: source.encoding.dtype(),
                        },
                        dest: DestExtent {
                            buffer: out,
                            offset: rect.dst_offset,
                            stride: dst_stride,
                        },
                    });
                    self.program.schedule.push(instr);
                }
                Value::Buffer(buffer) => {
                    let (shape, encoding) =
                        self.leaf_type(lowering.leaves.as_slice(), rect.leaf)?;
                    let input_bytes = encoding_nbytes(&shape, &encoding);
                    let whole = rect.is_byte_run()
                        && rect.src_offset == 0
                        && input_bytes == Some(rect.bytes());
                    if !whole {
                        self.runs(buffer, rect, out, &encoding, decl)?;
                        continue;
                    }
                    self.tile_map(
                        TileMapKind::Reblock,
                        None,
                        Some(DestExtent {
                            buffer: out,
                            offset: rect.dst_offset,
                            stride: storage_extent_for_shape(&shape, &encoding)?,
                        }),
                        vec![buffer],
                        vec![out],
                        TransformSpec::default(),
                    );
                }
            }
        }
        Ok(Value::Buffer(out))
    }

    /// Moves `rect` of the computed `buffer` into `out`, a contiguous run
    /// at a time: each a window on the buffer, copied.
    fn runs(
        &mut self,
        buffer: BufferId,
        rect: &Rect,
        out: BufferId,
        encoding: &Encoding,
        decl: &TensorDecl,
    ) -> Result<()> {
        let refused = || {
            Error::Unsupported(format!(
                "'{}' takes a slice of a computed buffer in more than {COMPUTED_RUNS} runs, or \
                 in runs of part of an element",
                decl.name
            ))
        };
        let (inner, outer) = rect.dims.split_last().ok_or_else(refused)?;
        let unit = encoding_dense_element_bytes(encoding).ok_or_else(refused)?;
        let bytes = u64::try_from(inner.count).ok().ok_or_else(refused)?;
        let count: i64 = outer.iter().map(|dim| dim.count).product();
        if inner.src_stride != 1
            || inner.dst_stride != 1
            || !bytes.is_multiple_of(unit)
            || count > COMPUTED_RUNS
        {
            return Err(refused());
        }
        for run in 0..count {
            let (mut rest, mut src, mut dst) = (run, 0i64, 0i64);
            for dim in outer.iter().rev() {
                let at = rest % dim.count;
                rest /= dim.count;
                src += at * dim.src_stride;
                dst += at * dim.dst_stride;
            }
            let at = |base: u64, step: i64| base.checked_add_signed(step).ok_or_else(refused);
            let (input, offset) = self.backing(buffer, at(rect.src_offset, src)?)?;
            let window = TensorDecl {
                shape: vec![i64::try_from(bytes / unit).ok().ok_or_else(refused)?],
                encoding: encoding.clone(),
                ..decl.clone()
            };
            let view = self.view_buffer(&window, false);
            self.create_view(input, view, offset, Extent::byte_run(bytes));
            self.tile_map(
                TileMapKind::Reblock,
                None,
                Some(DestExtent {
                    buffer: out,
                    offset: at(rect.dst_offset, dst)?,
                    stride: Extent::byte_run(bytes),
                }),
                vec![view],
                vec![out],
                TransformSpec::default(),
            );
        }
        Ok(())
    }

    fn convert(
        &mut self,
        value: Value,
        decl: TensorDecl,
        to: &Encoding,
        chunks: u32,
    ) -> Result<(Value, TensorDecl)> {
        let out = TensorDecl {
            encoding: to.clone(),
            ..decl.clone()
        };
        let value = match (decl.encoding.clone(), to.clone()) {
            (Encoding::Raw(_), Encoding::Raw(dtype)) => self.transform(
                value,
                &out,
                TileMapKind::Cast,
                TransformSpec {
                    to: Some(dtype_to_quant_marker(dtype)),
                    fp8_chunks: chunks,
                    ..TransformSpec::default()
                },
            )?,
            (Encoding::Quant(source), Encoding::Raw(dtype)) => {
                if source.logical_dtype != dtype {
                    return Err(Error::Contract(format!(
                        "Cast to raw {dtype:?} from a scheme whose logical type is {:?}",
                        source.logical_dtype
                    )));
                }
                self.transform(
                    value,
                    &out,
                    TileMapKind::Decode,
                    TransformSpec {
                        from: Some(source.scheme),
                        ..TransformSpec::default()
                    },
                )?
            }
            (Encoding::Raw(_), Encoding::Quant(target)) => {
                let metadata = self.quant_metadata_outputs(&out)?;
                self.encode(value, &out, target.scheme, &metadata, chunks)?
            }
            (Encoding::Quant(source), Encoding::Quant(target))
                if source.scheme.transcodes_to(target.scheme) =>
            {
                self.transform(
                    value,
                    &out,
                    TileMapKind::Transcode,
                    TransformSpec {
                        from: Some(source.scheme),
                        to: Some(target.scheme),
                        ..TransformSpec::default()
                    },
                )?
            }
            (Encoding::Quant(source), Encoding::Quant(target)) if source.widens_to(&target) => self
                .transform(
                    value,
                    &out,
                    TileMapKind::Transcode,
                    TransformSpec {
                        from: Some(source.scheme),
                        to: Some(target.scheme),
                        code_bits: Some((source.normalized_bits(), target.normalized_bits())),
                        ..TransformSpec::default()
                    },
                )?,
            (Encoding::Quant(source), Encoding::Quant(target)) if source.splits_to(&target) => {
                let metadata = self.quant_metadata_outputs(&out)?;
                self.split(value, &out, source.scheme, target.scheme, &metadata)?
            }
            (Encoding::Quant(_), Encoding::Quant(_)) => {
                return Err(Error::Internal(
                    "Cast between quantized schemes should have been rejected by infer".to_string(),
                ));
            }
        };
        Ok((value, out))
    }

    fn operand_bytes(&mut self, src: &Expr, decl: &TensorDecl) -> Result<(Value, Encoding)> {
        let ty = self
            .resolver
            .infer(src, &decl.name)
            .map_err(|err| annotate(err, &decl.name))?;
        if let Expr::Src(name) = src {
            return Ok((Value::Source(self.source_view(name)?), ty.encoding));
        }
        let lowering = compile(src, self.resolver.checked(), MAX_RUNS)?;
        let operand = TensorDecl {
            shape: ty.shape,
            encoding: ty.encoding.clone(),
            ..decl.clone()
        };
        Ok((self.emit(&lowering, &operand, Role::Operand)?, ty.encoding))
    }

    fn scale_factors(&mut self, by: &Expr, what: &str) -> Result<BufferId> {
        let Expr::Out(name) = by else {
            return Err(Error::Internal(format!(
                "'{what}' scale factors should have been rejected by infer"
            )));
        };
        match self.values.get(name).cloned() {
            Some(Value::Buffer(buffer)) => Ok(buffer),
            Some(Value::Source(source)) => {
                let decl = TensorDecl {
                    id: source.tensor_id,
                    name: name.clone(),
                    shape: source.shape.clone(),
                    encoding: source.encoding.clone(),
                    alignment: self.alignment,
                    visibility: Visibility::Public,
                };
                let dtype = source.encoding.dtype();
                let staged = self.transform(
                    Value::Source(source),
                    &decl,
                    TileMapKind::Cast,
                    TransformSpec {
                        to: Some(dtype_to_quant_marker(dtype)),
                        ..TransformSpec::default()
                    },
                )?;
                match staged {
                    Value::Buffer(buffer) => Ok(buffer),
                    Value::Source(_) => Err(Error::Internal(
                        "staged scale factors did not become a buffer".to_string(),
                    )),
                }
            }
            None => Err(Error::Contract(format!(
                "'{what}' scales by '{name}', which no earlier contract declares"
            ))),
        }
    }

    fn transform(
        &mut self,
        value: Value,
        decl: &TensorDecl,
        kind: TileMapKind,
        transform: TransformSpec,
    ) -> Result<Value> {
        self.transform_with(value, decl, kind, Vec::new(), transform)
    }

    fn transform_with(
        &mut self,
        value: Value,
        decl: &TensorDecl,
        kind: TileMapKind,
        extra: Vec<BufferId>,
        transform: TransformSpec,
    ) -> Result<Value> {
        let out = self.allocate(decl, true)?;
        let mut inputs = Vec::new();
        let source = match value {
            Value::Source(source) => Some(self.source_extent(&source)?),
            Value::Buffer(buffer) => {
                inputs.push(buffer);
                None
            }
        };
        inputs.extend(extra);
        let transform = self.with_block_scale_source(transform, source.as_ref());
        self.tile_map(
            kind,
            source,
            Some(full_dest_extent(out, decl)?),
            inputs,
            vec![out],
            transform,
        );
        Ok(Value::Buffer(out))
    }

    fn encode(
        &mut self,
        value: Value,
        decl: &TensorDecl,
        scheme: QuantScheme,
        metadata: &[TensorDecl],
        chunks: u32,
    ) -> Result<Value> {
        if metadata.is_empty() {
            return self.transform(
                value,
                decl,
                TileMapKind::Encode,
                TransformSpec {
                    to: Some(scheme),
                    fp8_chunks: chunks,
                    ..TransformSpec::default()
                },
            );
        }
        let outputs = self.encoded_planes(decl, metadata)?;
        self.encode_into(value, scheme, chunks, outputs.clone())?;
        self.publish_encoded(metadata, &outputs)
    }

    /// The parts of a weight joined along its rows, each encoded into the
    /// rows it takes of the weight's codes and of the planes beside them:
    /// no more than one is read at a time, where a join of them would hold
    /// the weight as it is stored.
    fn encode_joined(
        &mut self,
        parts: &[Expr],
        decl: &TensorDecl,
        scheme: QuantScheme,
        bare: &mut BTreeSet<String>,
    ) -> Result<Value> {
        let metadata = self.quant_metadata_outputs(decl)?;
        let outputs = self.encoded_planes(decl, &metadata)?;
        let mut first = 0i64;
        for part in parts {
            let ty = self.resolver.infer(part, &decl.name)?;
            let rows = *ty.shape.first().or_overflow("a joined part of no rows")?;
            let operand = TensorDecl {
                shape: ty.shape,
                encoding: ty.encoding,
                ..decl.clone()
            };
            let (value, _) = self.operand_bytes(part, &operand)?;
            bare.extend(self.bare_codes(part, &operand, &value, &decl.encoding)?);
            let planes = std::iter::once(decl).chain(&metadata).zip(&outputs);
            let views = planes
                .map(|(plane, &buffer)| self.rows_of(plane, buffer, first, rows))
                .collect::<Result<_>>()?;
            self.encode_into(value, scheme, 0, views)?;
            first += rows;
        }
        self.publish_encoded(&metadata, &outputs)
    }

    /// A view of `rows` rows of `plane`, held in `buffer`, from `first` on.
    fn rows_of(
        &mut self,
        plane: &TensorDecl,
        buffer: BufferId,
        first: i64,
        rows: i64,
    ) -> Result<BufferId> {
        let window = |rows: i64| {
            let mut shape = plane.shape.clone();
            shape[0] = rows;
            shape
        };
        let bytes = |rows: i64| {
            encoding_nbytes(&window(rows), &plane.encoding).or_overflow("a view of a plane's rows")
        };
        let (offset, bytes) = (bytes(first)?, bytes(rows)?);
        let decl = TensorDecl {
            shape: window(rows),
            ..plane.clone()
        };
        let view = self.view_buffer(&decl, false);
        self.create_view(buffer, view, offset, Extent::byte_run(bytes));
        Ok(view)
    }

    /// The buffers of an encoded weight's codes and of the planes beside them.
    fn encoded_planes(
        &mut self,
        decl: &TensorDecl,
        metadata: &[TensorDecl],
    ) -> Result<Vec<BufferId>> {
        std::iter::once(decl)
            .chain(metadata)
            .map(|decl| self.allocate(decl, false))
            .collect()
    }

    fn encode_into(
        &mut self,
        value: Value,
        scheme: QuantScheme,
        chunks: u32,
        outputs: Vec<BufferId>,
    ) -> Result<()> {
        let mut inputs = Vec::new();
        let source = match value {
            Value::Source(source) => Some(self.source_extent(&source)?),
            Value::Buffer(buffer) => {
                inputs.push(buffer);
                None
            }
        };
        let transform = self.with_block_scale_source(
            TransformSpec {
                to: Some(scheme),
                fp8_chunks: chunks,
                ..TransformSpec::default()
            },
            source.as_ref(),
        );
        self.tile_map(
            TileMapKind::Encode,
            source,
            None,
            inputs,
            outputs,
            transform,
        );
        Ok(())
    }

    /// Publishes the planes beside an encoded weight, and answers its codes.
    fn publish_encoded(&mut self, metadata: &[TensorDecl], outputs: &[BufferId]) -> Result<Value> {
        for (decl, buffer) in metadata.iter().zip(outputs.iter().skip(1)) {
            self.resolver.publish(
                &decl.name,
                TensorType {
                    shape: decl.shape.clone(),
                    encoding: decl.encoding.clone(),
                },
            );
            self.values
                .insert(decl.name.clone(), Value::Buffer(*buffer));
            if decl.visibility == Visibility::Public {
                self.finalize(*buffer, &decl.name)?;
            }
        }
        Ok(Value::Buffer(outputs[0]))
    }

    /// `value`'s blocks of `from` landed as the codes of `to` (`decl`) and
    /// their factors (`metadata`), as an encode lands its codes and scales.
    fn split(
        &mut self,
        value: Value,
        decl: &TensorDecl,
        from: QuantScheme,
        to: QuantScheme,
        metadata: &[TensorDecl],
    ) -> Result<Value> {
        let out = self.allocate(decl, false)?;
        let mut inputs = Vec::new();
        let source = match value {
            Value::Source(source) => Some(self.source_extent(&source)?),
            Value::Buffer(buffer) => {
                inputs.push(buffer);
                None
            }
        };
        let mut outputs = vec![out];
        for factors in metadata {
            outputs.push(self.allocate(factors, false)?);
        }
        self.tile_map(
            TileMapKind::Split,
            source,
            None,
            inputs,
            outputs.clone(),
            TransformSpec {
                from: Some(from),
                to: Some(to),
                ..TransformSpec::default()
            },
        );
        for (decl, buffer) in metadata.iter().zip(outputs.iter().skip(1)) {
            self.resolver.publish(
                &decl.name,
                TensorType {
                    shape: decl.shape.clone(),
                    encoding: decl.encoding.clone(),
                },
            );
            self.values
                .insert(decl.name.clone(), Value::Buffer(*buffer));
            if decl.visibility == Visibility::Public {
                self.finalize(*buffer, &decl.name)?;
            }
        }
        Ok(Value::Buffer(out))
    }

    fn repack(&mut self, value: Value, spec: RepackSpec, decl: &TensorDecl) -> Result<Value> {
        let out = self.allocate(decl, true)?;
        let mut inputs = Vec::new();
        let repack = spec;
        let (source, input_bytes) = match value {
            Value::Source(source) => {
                let extent = self.source_extent(&source)?;
                let bytes = extent.span_bytes;
                (Some(extent), bytes)
            }
            Value::Buffer(buffer) => {
                let bytes = self.buffer_bytes(buffer)?;
                inputs.push(buffer);
                (None, bytes)
            }
        };
        let stage_bytes = repack_stage_bytes(repack)?;
        self.tile_map(
            TileMapKind::Repack,
            source,
            Some(full_dest_extent(out, decl)?),
            inputs,
            vec![out],
            TransformSpec {
                repack: Some(repack),
                scratch_bytes: input_bytes
                    .checked_add(stage_bytes)
                    .or_overflow("Repack scratch bytes")?,
                ..TransformSpec::default()
            },
        );
        Ok(Value::Buffer(out))
    }

    fn realize(
        &mut self,
        value: Value,
        decl: &TensorDecl,
        visibility: Visibility,
    ) -> Result<Value> {
        let decl = &TensorDecl {
            visibility,
            ..decl.clone()
        };
        if visibility == Visibility::Internal {
            let buffer = match value {
                Value::Buffer(buffer) => {
                    self.attach_type(buffer, decl)?;
                    buffer
                }
                Value::Source(source) => {
                    let buffer = self.allocate_as(decl, true, true)?;
                    self.extent_write(source, buffer, &decl.shape)?;
                    buffer
                }
            };
            return Ok(Value::Buffer(buffer));
        }
        let buffer = match value {
            Value::Buffer(buffer) => {
                self.promote_buffer(buffer, decl)?;
                buffer
            }
            Value::Source(source) => {
                let buffer = self.allocate(decl, false)?;
                self.extent_write(source, buffer, &decl.shape)?;
                buffer
            }
        };
        self.finalize(buffer, &decl.name)?;
        Ok(Value::Buffer(buffer))
    }

    fn finalize(&mut self, buffer: BufferId, name: &str) -> Result<()> {
        if !self.finalized.insert(name.to_string()) {
            return Err(Error::Contract(format!(
                "duplicate runtime tensor '{name}'"
            )));
        }
        let instr = self.next_instr();
        self.program.instrs.push(StorageInstr::Finalize {
            id: instr,
            tensor: buffer,
            name: name.to_string(),
        });
        self.program.schedule.push(instr);
        Ok(())
    }

    fn leaf(&mut self, leaves: &[Leaf], index: usize) -> Result<Value> {
        let leaf = leaves
            .get(index)
            .ok_or_else(|| Error::Internal(format!("lowering has no leaf {index}")))?
            .clone();
        match leaf {
            Leaf::Checkpoint(name) => Ok(Value::Source(self.source_view(&name)?)),
            Leaf::Contract(name) => self
                .values
                .get(&name)
                .cloned()
                .ok_or_else(|| Error::Contract(format!("reads '{name}' before it exists"))),
        }
    }

    fn leaf_type(&self, leaves: &[Leaf], index: usize) -> Result<(Vec<i64>, Encoding)> {
        let leaf = leaves
            .get(index)
            .ok_or_else(|| Error::Internal(format!("lowering has no leaf {index}")))?;
        let ty =
            self.resolver.checked().type_of(leaf).ok_or_else(|| {
                Error::Contract(format!("'{}' has no resolved type", leaf.name()))
            })?;
        Ok((ty.shape.clone(), ty.encoding.clone()))
    }

    fn source_view(&mut self, name: &str) -> Result<SourceView> {
        let raw = self
            .sources
            .by_name(name)
            .ok_or_else(|| Error::Checkpoint(format!("has no tensor named '{name}'")))?;
        let encoding = crate::types::normalize_encoding(&raw.encoding);
        if encoding_dense_element_bytes(&encoding).is_none()
            && encoding_nbytes(&raw.shape, &encoding) != Some(raw.span_bytes)
        {
            return Err(Error::Checkpoint(format!(
                "packed tensor '{name}' has non-affine physical size {}",
                raw.span_bytes
            )));
        }
        Ok(SourceView {
            tensor_id: raw.id,
            shape: raw.shape.clone(),
            encoding: encoding.clone(),
            offset_bytes: 0,
            stride: storage_extent_for_shape(&raw.shape, &encoding)?,
        })
    }

    fn quant_metadata_outputs(&mut self, decl: &TensorDecl) -> Result<Vec<TensorDecl>> {
        let Encoding::Quant(spec) = &decl.encoding else {
            return Err(Error::Internal(
                "quant_metadata_outputs on a non-quantized declaration".to_string(),
            ));
        };
        let layout =
            ScaleLayout::for_encode(spec, &decl.shape).map_err(|err| annotate(err, &decl.name))?;
        let scales = self.generated_metadata_decl(
            decl,
            &layout,
            layout.suffix,
            &layout.shape,
            &layout.encoding,
        )?;
        let zero_point = match &layout.zero_point {
            Some(second) => Some(self.generated_metadata_decl(
                decl,
                &layout,
                second.suffix,
                &second.shape,
                &second.encoding,
            )?),
            None => None,
        };
        self.program.attachments.push(QuantAttachment {
            tensor: decl.id,
            scale_tensor: scales.id,
            zero_point_tensor: zero_point.as_ref().map(|decl| decl.id),
            granularity: layout.granularity,
            group_size: layout.group_size,
            channel_axis: layout.channel_axis,
            scale_form: layout.scale_form,
        });
        let mut out = vec![scales];
        out.extend(zero_point);
        Ok(out)
    }

    fn generated_metadata_decl(
        &mut self,
        weight: &TensorDecl,
        layout: &ScaleLayout,
        suffix: &str,
        shape: &[i64],
        encoding: &Encoding,
    ) -> Result<TensorDecl> {
        let name = layout
            .naming
            .apply(&weight.name, suffix)
            .map_err(|err| annotate(err, &weight.name))?;
        let id = TensorId(self.next_generated_tensor);
        self.next_generated_tensor = self.next_generated_tensor.saturating_add(1);
        Ok(TensorDecl {
            id,
            name,
            shape: shape.to_vec(),
            encoding: encoding.clone(),
            alignment: self.alignment,
            visibility: weight.visibility,
        })
    }

    fn tile_map(
        &mut self,
        kind: TileMapKind,
        source: Option<SourceExtent>,
        dest: Option<DestExtent>,
        inputs: Vec<BufferId>,
        outputs: Vec<BufferId>,
        transform: TransformSpec,
    ) {
        let instr = self.next_instr();
        self.program.instrs.push(StorageInstr::TileMap {
            id: instr,
            kind,
            source,
            dest,
            inputs,
            outputs,
            tile: TileSpec {
                max_tile_bytes: self.program.target.max_tile_bytes,
            },
            transform,
        });
        self.program.schedule.push(instr);
    }

    fn extent_write(&mut self, source: SourceView, dest: BufferId, shape: &[i64]) -> Result<()> {
        let source_extent = self.source_extent(&source)?;
        let bytes =
            encoding_nbytes(shape, &source.encoding).or_overflow("extent write byte size")?;
        let instr = self.next_instr();
        self.program.instrs.push(StorageInstr::ExtentWrite {
            id: instr,
            source: SourceExtent {
                span_bytes: bytes,
                ..source_extent
            },
            dest: DestExtent {
                buffer: dest,
                offset: 0,
                stride: storage_extent_for_shape(shape, &source.encoding)?,
            },
        });
        self.program.schedule.push(instr);
        Ok(())
    }

    fn with_block_scale_source(
        &self,
        mut transform: TransformSpec,
        source: Option<&SourceExtent>,
    ) -> TransformSpec {
        transform.metadata_source = source.and_then(|source| {
            let raw = self.sources.tensor(source.tensor_id)?;
            self.sources.fp8_block_scale(raw).map(|scale| scale.id)
        });
        transform
    }

    fn source_extent(&self, source: &SourceView) -> Result<SourceExtent> {
        let raw = self.raw(source.tensor_id)?;
        let span_bytes = encoding_nbytes(&source.shape, &source.encoding)
            .or_overflow("source extent byte size")?;
        let physical_bytes = strided_physical_source_bytes(&source.stride)?;
        let source_end = source
            .offset_bytes
            .checked_add(physical_bytes)
            .or_overflow("source extent end")?;
        if source_end > raw.span_bytes {
            return Err(Error::Contract(format!(
                "source extent for '{}' exceeds tensor span",
                raw.name
            )));
        }
        Ok(SourceExtent {
            file_id: raw.file_id,
            tensor_id: raw.id,
            file_offset: raw
                .file_offset
                .checked_add(source.offset_bytes)
                .or_overflow("source extent file offset")?,
            span_bytes,
            stride: source.stride.clone(),
            dtype: source.encoding.dtype(),
        })
    }

    fn allocate(&mut self, decl: &TensorDecl, temporary: bool) -> Result<BufferId> {
        self.allocate_as(decl, temporary, !temporary)
    }

    fn allocate_as(
        &mut self,
        decl: &TensorDecl,
        temporary: bool,
        declared: bool,
    ) -> Result<BufferId> {
        let buffer = BufferId(self.next_buffer);
        self.next_buffer += 1;
        let bytes = encoding_nbytes(&decl.shape, &decl.encoding)
            .or_overflow(format!("'{}' byte size", decl.name))?;
        self.program.buffers.push(BufferDecl {
            id: buffer,
            tensor: declared.then_some(decl.id),
            ty: crate::contract::TensorType::new(decl.shape.clone(), decl.encoding.clone()),
            bytes,
            alignment: decl.alignment,
            temporary,
            persistent_offset: None,
            scratch_offset: None,
        });
        if declared {
            self.declare(decl.clone());
        }
        let instr = self.next_instr();
        self.program
            .instrs
            .push(StorageInstr::Allocate { id: instr, buffer });
        self.program.schedule.push(instr);
        Ok(buffer)
    }

    /// The buffer holding `buffer`'s bytes, and where `offset` into it
    /// lies there: `buffer` itself, or what the views it is windows.
    fn backing(&self, buffer: BufferId, offset: u64) -> Result<(BufferId, u64)> {
        let (mut buffer, mut offset) = (buffer, offset);
        while let Some(&(input, at)) = self.views.get(&buffer) {
            buffer = input;
            offset = offset.checked_add(at).or_overflow("view offset")?;
        }
        Ok((buffer, offset))
    }

    /// Makes `output` the window of `input` that `stride` lays from `offset`.
    fn create_view(&mut self, input: BufferId, output: BufferId, offset: u64, stride: Extent) {
        let instr = self.next_instr();
        self.program.instrs.push(StorageInstr::CreateView {
            id: instr,
            input,
            output,
            view: DestExtent {
                buffer: output,
                offset,
                stride,
            },
        });
        self.program.schedule.push(instr);
        self.views.insert(output, (input, offset));
    }

    fn view_buffer(&mut self, decl: &TensorDecl, declared: bool) -> BufferId {
        let buffer = BufferId(self.next_buffer);
        self.next_buffer += 1;
        self.program.buffers.push(BufferDecl {
            id: buffer,
            tensor: declared.then_some(decl.id),
            ty: crate::contract::TensorType::new(decl.shape.clone(), decl.encoding.clone()),
            bytes: 0,
            alignment: decl.alignment,
            temporary: false,
            persistent_offset: None,
            scratch_offset: None,
        });
        if declared {
            self.declare(decl.clone());
        }
        buffer
    }

    fn attach_type(&mut self, buffer: BufferId, decl: &TensorDecl) -> Result<()> {
        self.claim(buffer, decl)?;
        self.declare(decl.clone());
        Ok(())
    }

    fn promote_buffer(&mut self, buffer: BufferId, decl: &TensorDecl) -> Result<()> {
        self.claim(buffer, decl)?.temporary = false;
        self.declare(decl.clone());
        Ok(())
    }

    fn claim(&mut self, buffer: BufferId, decl: &TensorDecl) -> Result<&mut BufferDecl> {
        let bytes = encoding_nbytes(&decl.shape, &decl.encoding)
            .or_overflow(format!("'{}' byte size", decl.name))?;
        let existing = self
            .program
            .buffers
            .get_mut(buffer.0 as usize)
            .filter(|candidate| candidate.id == buffer)
            .ok_or_else(|| Error::Internal(format!("buffer {} does not exist", buffer.0)))?;
        if let Some(existing_id) = existing.tensor
            && existing_id != decl.id
        {
            return Err(Error::Contract(format!(
                "buffer {} already belongs to tensor {}, cannot name it {}",
                buffer.0, existing_id.0, decl.id.0
            )));
        }
        if existing.bytes != 0 && existing.bytes != bytes {
            return Err(Error::Contract(format!(
                "buffer {} holds {} bytes, which is not the {bytes} '{}' declares",
                buffer.0, existing.bytes, decl.name
            )));
        }
        existing.tensor = Some(decl.id);
        existing.ty = crate::contract::TensorType::new(decl.shape.clone(), decl.encoding.clone());
        Ok(existing)
    }

    fn declare(&mut self, decl: TensorDecl) {
        match self.tensor_at.get(&decl.id) {
            Some(at) => self.program.tensors[*at] = decl,
            None => {
                self.tensor_at.insert(decl.id, self.program.tensors.len());
                self.program.tensors.push(decl);
            }
        }
    }

    fn buffer_bytes(&self, buffer: BufferId) -> Result<u64> {
        self.program
            .buffers
            .get(buffer.0 as usize)
            .filter(|decl| decl.id == buffer)
            .map(|decl| decl.bytes)
            .ok_or_else(|| Error::Internal(format!("buffer {} does not exist", buffer.0)))
    }

    fn raw(&self, id: TensorId) -> Result<&RawTensor> {
        self.sources
            .tensor(id)
            .ok_or_else(|| Error::Checkpoint(format!("missing source tensor {}", id.0)))
    }

    fn next_instr(&mut self) -> InstrId {
        let id = InstrId(self.next_instr);
        self.next_instr += 1;
        id
    }
}

fn block_sizes(operand: &[i64], factors: &[i64]) -> Result<Vec<i64>> {
    if operand.len() != factors.len() {
        return Err(Error::Internal(
            "scale factors of a different rank should have been rejected by infer".to_string(),
        ));
    }
    operand
        .iter()
        .zip(factors)
        .map(|(&extent, &count)| {
            if count <= 0 || extent % count != 0 {
                return Err(Error::Internal(
                    "scale factors that do not block the operand should have been \
                     rejected by infer"
                        .to_string(),
                ));
            }
            Ok(extent / count)
        })
        .collect()
}

fn source_scheme(encoding: &Encoding) -> Option<QuantScheme> {
    match encoding {
        Encoding::Quant(spec) => Some(spec.scheme),
        Encoding::Raw(_) => None,
    }
}

struct ScaleLayout {
    suffix: &'static str,
    /// The second companion (`QuantAttachment::zero_point_tensor`): an
    /// affine bank's zero points, an NVFP4 bank's f32 tensor scales.
    zero_point: Option<Companion>,
    naming: MetaNaming,
    shape: Vec<i64>,
    encoding: Encoding,
    granularity: QuantGranularity,
    group_size: u32,
    channel_axis: u32,
    scale_form: ScaleForm,
}

struct Companion {
    suffix: &'static str,
    shape: Vec<i64>,
    encoding: Encoding,
}

fn axis(at: usize) -> u32 {
    u32::try_from(at).unwrap_or(u32::MAX)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetaNaming {
    Extend,
    ReplaceWeight,
}

impl MetaNaming {
    fn apply(self, name: &str, suffix: &str) -> Result<String> {
        match self {
            Self::Extend => Ok(format!("{name}{suffix}")),
            Self::ReplaceWeight => match name.strip_suffix(".weight") {
                Some(stem) => Ok(format!("{stem}{suffix}")),
                None => Ok(format!("{name}{suffix}")),
            },
        }
    }
}

impl ScaleLayout {
    fn for_encode(spec: &crate::types::QuantSpec, shape: &[i64]) -> Result<Self> {
        let scheme = spec.scheme;
        let Some((_rows, cols)) = crate::types::rectangle(shape) else {
            return Err(Error::Contract(format!(
                "encoding to {scheme:?} scales a [rows, cols] rectangle, so it \
                 cannot produce scales for the rank-{} shape {shape:?}",
                shape.len()
            )));
        };
        let cols = &cols;
        let lead = &shape[..shape.len() - 1];
        match scheme {
            QuantScheme::Fp8E4M3 | QuantScheme::Int8Symmetric => Ok(Self {
                suffix: "_scale_inv",
                zero_point: None,
                naming: MetaNaming::Extend,
                shape: lead.to_vec(),
                encoding: Encoding::Raw(DType::F32),
                granularity: QuantGranularity::PerChannel,
                group_size: 0,
                channel_axis: axis(lead.len() - 1),
                scale_form: ScaleForm::F32Factors,
            }),
            QuantScheme::Mxfp4E2M1E8M0 => {
                if cols % 32 != 0 {
                    return Err(Error::Contract(format!(
                        "encoding to MXFP4 blocks 32 columns under one scale, \
                         but the output has {cols}"
                    )));
                }
                Ok(Self {
                    suffix: ".scales",
                    zero_point: None,
                    naming: MetaNaming::Extend,
                    shape: crate::types::grouped_shape(lead, cols / 32),
                    encoding: Encoding::Raw(DType::E8m0),
                    granularity: QuantGranularity::PerGroup,
                    group_size: 32,
                    channel_axis: axis(lead.len()),
                    scale_form: ScaleForm::RawE8M0,
                })
            }
            QuantScheme::Nvfp4E2M1E4M3 => {
                let group = crate::codec::nvfp4::GROUP as i64;
                if cols % group != 0 {
                    return Err(Error::Contract(format!(
                        "encoding to NVFP4 blocks {group} columns under one scale, \
                         but the output has {cols}"
                    )));
                }
                // An e4m3 scale per 16 codes, under an f32 tensor scale per row
                // (`term::plane_name`'s `.scales` and `.global_scales`).
                Ok(Self {
                    suffix: dtype::SCALES,
                    zero_point: Some(Companion {
                        suffix: dtype::GLOBAL_SCALES,
                        shape: lead.to_vec(),
                        encoding: Encoding::Raw(DType::F32),
                    }),
                    naming: MetaNaming::Extend,
                    shape: crate::types::grouped_shape(lead, cols / group),
                    encoding: Encoding::Raw(DType::E4m3),
                    granularity: QuantGranularity::PerGroup,
                    group_size: 16,
                    channel_axis: axis(lead.len()),
                    scale_form: ScaleForm::E4m3TensorScaled,
                })
            }
            QuantScheme::Int4B8 | QuantScheme::Int8B128 => {
                let group = spec.normalized_group_size();
                if group == 0 || cols % i64::from(group) != 0 {
                    return Err(Error::Contract(format!(
                        "{scheme:?} groups {group} columns under one gain, but the \
                         output has {cols}"
                    )));
                }
                Ok(Self {
                    suffix: dtype::SCALES,
                    zero_point: None,
                    naming: MetaNaming::Extend,
                    shape: crate::types::grouped_shape(lead, cols / i64::from(group)),
                    encoding: Encoding::Raw(DType::F16),
                    granularity: QuantGranularity::PerGroup,
                    group_size: group,
                    channel_axis: axis(lead.len()),
                    scale_form: ScaleForm::F16Gains,
                })
            }
            QuantScheme::MlxAffineU4 => {
                // The group the destination states (32, 64 or 128 columns):
                // the encode scales by it, and the scales are laid by it.
                let group = spec.normalized_group_size();
                if group == 0 || cols % i64::from(group) != 0 {
                    return Err(Error::Contract(format!(
                        "encoding to MLX affine groups {group} columns under one \
                         scale, but the output has {cols}"
                    )));
                }
                let shape = crate::types::grouped_shape(lead, cols / i64::from(group));
                Ok(Self {
                    suffix: ".scales",
                    zero_point: Some(Companion {
                        suffix: ".biases",
                        shape: shape.clone(),
                        encoding: Encoding::Raw(DType::Bf16),
                    }),
                    naming: MetaNaming::ReplaceWeight,
                    shape,
                    encoding: Encoding::Raw(DType::Bf16),
                    granularity: QuantGranularity::PerGroup,
                    group_size: group,
                    channel_axis: axis(lead.len()),
                    scale_form: ScaleForm::Bf16AffineFactors,
                })
            }
            other => Err(Error::Contract(format!(
                "no encode kernel writes {other:?}, so a declaration cannot ask \
                 to be quantized into it"
            ))),
        }
    }
}

fn check_declared_encoding(contract: &TensorContract, decl: &TensorDecl) -> Result<()> {
    if contract.encoding == decl.encoding {
        return Ok(());
    }
    Err(Error::Contract(format!(
        "declares {:?} but its expression yields {:?}; a change of \
         representation is an explicit cast",
        contract.encoding, decl.encoding
    )))
}

fn annotate(err: Error, name: &str) -> Error {
    match err {
        Error::Contract(msg) => Error::Contract(format!("'{name}': {msg}")),
        Error::Shard(msg) => Error::Shard(format!("'{name}': {msg}")),
        other => other,
    }
}

fn dtype_to_quant_marker(dtype: DType) -> QuantScheme {
    match dtype {
        DType::E4m3 => QuantScheme::Fp8E4M3,
        DType::E5m2 => QuantScheme::Fp8E5M2,
        DType::I8 | DType::U8 => QuantScheme::Int8Symmetric,
        _ => QuantScheme::None,
    }
}

/// Whether `view`, of the FP8 codes `raw` (a byte each), reads its rows one
/// after another as `raw` stores them, whole or the same columns of each: what
/// the block a code lies in is counted by.
fn reads_rows_as_stored(raw: &RawTensor, view: &SourceView) -> bool {
    let (Some((rows, cols)), Some((_, stored))) = (rectangle(&view.shape), rectangle(&raw.shape))
    else {
        return false;
    };
    let mut dims: Vec<(i64, i64)> = (view.stride.dims.iter())
        .filter(|dim| dim.count != 1)
        .map(|dim| (dim.src_stride, dim.count))
        .collect();
    dims.sort_unstable();
    let mut run = i64::from(view.stride.element_bytes);
    let mut dims = dims.into_iter().peekable();
    while let Some((_, count)) = dims.next_if(|(stride, _)| *stride == run) {
        run *= count;
    }
    if dims.peek().is_none() {
        return run == rows * cols && (cols == stored || rows == 1);
    }
    let mut pitch = stored;
    run == cols
        && dims.all(|(stride, count)| {
            let next = stride == pitch;
            pitch *= count;
            next
        })
}

fn source_is_dense(source: &SourceView) -> Result<bool> {
    Ok(source.stride == storage_extent_for_shape(&source.shape, &source.encoding)?)
}
