use std::collections::HashMap;

const MAGIC: u32 = 0x0723_0203;

const OP_NAME: u32 = 5;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COOPERATIVE_MATRIX_LOAD: u32 = 4457;
const OP_COOPERATIVE_MATRIX_STORE: u32 = 4458;

const MEMORY_ALIGNED: u32 = 2;

const MODE_LOCAL_SIZE: u32 = 17;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const DECORATION_MATRIX_STRIDE: u32 = 7;
const DECORATION_NON_WRITABLE: u32 = 24;
const DECORATION_BINDING: u32 = 33;
const DECORATION_OFFSET: u32 = 35;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_WORKGROUP: u32 = 4;
const STORAGE_STORAGE_BUFFER: u32 = 12;
const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUFFER_BLOCK: u32 = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declared {
    pub local: [u32; 3],

    /// The workgroup memory the module's variables take, laid one after
    /// another as Vulkan counts it (the standard storage buffer layout).
    pub shared: u32,

    pub bindings: u32,
    pub used: Vec<bool>,

    pub writable: Vec<bool>,

    /// The bytes of an element of each binding's array: what a view's first
    /// byte is a multiple of (0 where the binding is no array).
    pub stride: Vec<u32>,

    pub push_bytes: u32,

    /// The fire block's uniform (`PIE_PARAMS_FIRED`), where the module reads
    /// some of its scalars.
    pub fire: Option<Fire>,

    /// The bindings a pool segment sits at (`PIE_POOL_SEGMENTS`, its
    /// variables named `pie_seg0`..`pie_seg3`): bit `i` binding `i`. Only
    /// these are written after a recording binds them (a segment backed or
    /// given back), so only these are laid update-after-bind.
    pub segments: u64,

    /// The bindings a pair's score room sits at (`kernels/attn/score.slang`,
    /// its variables named `pie_room_*`): bit `i` binding `i`. Written in a
    /// recording as the room moves (an unpark, an evacuation), so laid
    /// update-after-bind.
    pub rooms: u64,
}

/// Whether a variable of `name` is a score room's.
fn is_room(name: &str) -> bool {
    name.starts_with("pie_room_")
}

/// Whether a variable of `name` is a pool segment's (`kernels/prim/pool.slang`).
fn is_segment(name: &str) -> bool {
    name.strip_prefix("pie_seg")
        .and_then(|rest| rest.chars().next())
        .is_some_and(|c| c.is_ascii_digit())
}

/// The literal string of an `OpName`'s words: UTF-8, nul-terminated.
fn literal(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// The scalars a module reads from the fire block: the uniform's binding,
/// its bytes (the scalars', as pushed), and the byte runs of the scalars it
/// reads there and never from the push block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fire {
    pub binding: u32,
    pub bytes: u32,
    pub words: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Malformed {
    Truncated,
    NotSpirv,
    ZeroLengthInstruction,
    NoLocalSize,
    /// A binding the module declares as something other than a storage
    /// buffer, which every layout here binds it as.
    NotStorage {
        binding: u32,
    },
    /// A workgroup variable of a size not read.
    Workgroup,
    /// A cooperative matrix read from or written to an array whose elements
    /// keep no boundary of `needs` bytes, but one of `keeps`.
    Matrix {
        needs: u32,
        keeps: u32,
    },
    /// A second uniform block, or one whose size the parser cannot read:
    /// the fire block is one (`PIE_PARAMS_FIRED`).
    Fire {
        binding: u32,
    },
}

impl std::fmt::Display for Malformed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => f.write_str("the SPIR-V is truncated"),
            Self::NotSpirv => f.write_str("the bytes are not SPIR-V"),
            Self::ZeroLengthInstruction => f.write_str("a zero-length SPIR-V instruction"),
            Self::NoLocalSize => f.write_str("the module states no LocalSize"),
            Self::NotStorage { binding } => write!(
                f,
                "binding {binding} is not a storage buffer, and its pipeline layout binds one"
            ),
            Self::Workgroup => f.write_str("a workgroup variable is of a size not read"),
            Self::Matrix { needs, keeps } => write!(
                f,
                "a cooperative matrix lies on a boundary of {needs} bytes, and the elements of \
                 the array it is read from or written to keep one of {keeps}"
            ),
            Self::Fire { binding } => write!(
                f,
                "binding {binding} is a uniform block beside another, or of a size not read; \
                 a kernel reads its fire block from one (`PIE_PARAMS_FIRED`)"
            ),
        }
    }
}

/// The boundary a cooperative matrix's load or store with these memory
/// operands needs: the one it states, else the 16 bytes Vulkan asks of a row
/// that long or longer.
fn boundary(operands: &[u32]) -> u32 {
    match operands {
        [mask, stated, ..] if mask & MEMORY_ALIGNED != 0 => *stated,
        _ => 16,
    }
}

pub fn words(code: &[u8]) -> Result<Vec<u32>, Malformed> {
    if !code.len().is_multiple_of(4) {
        return Err(Malformed::Truncated);
    }
    Ok(code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

pub fn declared(words: &[u32]) -> Result<Declared, Malformed> {
    if words.len() < 5 {
        return Err(Malformed::Truncated);
    }
    if words[0] != MAGIC {
        return Err(Malformed::NotSpirv);
    }
    let mut local = None;
    let mut highest: Option<u32> = None;
    let mut bound: Vec<(u32, u32)> = Vec::new();
    let mut non_writable: Vec<u32> = Vec::new();
    let mut constants: HashMap<u32, u32> = HashMap::new();
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut push_variables: Vec<u32> = Vec::new();
    let mut blocks: Vec<u32> = Vec::new();
    let mut push_variable: Option<u32> = None;
    // Each access chain's base and first index (a constant's id), and each
    // whole load's pointer (no index).
    let mut chains: Vec<(u32, Option<u32>)> = Vec::new();
    // Each variable's pointer type and storage class; types decorated
    // BufferBlock (a storage buffer in the Uniform class, older SPIR-V).
    let mut variables: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut buffer_blocks: Vec<u32> = Vec::new();
    // The pointer types of the workgroup variables, in the module's order.
    let mut workgroup: Vec<u32> = Vec::new();
    // Each access chain's pointer type by its id, and each cooperative
    // matrix's pointer with the boundary its load or store needs.
    let mut chained: HashMap<u32, u32> = HashMap::new();
    let mut matrices: Vec<(u32, u32)> = Vec::new();
    let mut offsets: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut types: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
    let mut strides: HashMap<u32, (Option<u32>, Option<u32>)> = HashMap::new();
    // The ids named as a pool segment's variable.
    let mut segment_names: Vec<u32> = Vec::new();
    // The ids named as a score room's variable.
    let mut room_names: Vec<u32> = Vec::new();

    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if count == 0 {
            return Err(Malformed::ZeroLengthInstruction);
        }
        let end = i.checked_add(count).ok_or(Malformed::Truncated)?;
        if end > words.len() {
            return Err(Malformed::Truncated);
        }
        let w = &words[i..end];
        match op {
            OP_NAME if count >= 3 => {
                let name = literal(&w[2..]);
                if is_segment(&name) {
                    segment_names.push(w[1]);
                } else if is_room(&name) {
                    room_names.push(w[1]);
                }
            }
            OP_EXECUTION_MODE if count >= 6 && w[2] == MODE_LOCAL_SIZE => {
                local = Some([w[3], w[4], w[5]]);
            }
            OP_DECORATE if count >= 3 && w[2] == DECORATION_NON_WRITABLE => {
                non_writable.push(w[1]);
            }
            OP_DECORATE if count >= 3 && w[2] == DECORATION_BUFFER_BLOCK => {
                buffer_blocks.push(w[1]);
            }
            OP_DECORATE if count >= 3 && w[2] == DECORATION_BLOCK => {
                blocks.push(w[1]);
            }
            OP_DECORATE if count >= 4 => match w[2] {
                DECORATION_BINDING => {
                    highest = Some(highest.map_or(w[3], |h| h.max(w[3])));
                    bound.push((w[1], w[3]));
                }
                DECORATION_ARRAY_STRIDE => strides.entry(w[1]).or_default().0 = Some(w[3]),
                DECORATION_MATRIX_STRIDE => strides.entry(w[1]).or_default().1 = Some(w[3]),
                _ => {}
            },
            OP_CONSTANT if count >= 4 => {
                constants.insert(w[2], w[3]);
            }
            OP_TYPE_POINTER if count >= 4 => {
                pointers.insert(w[1], w[3]);
            }
            OP_VARIABLE if count >= 4 && w[3] == STORAGE_PUSH_CONSTANT => {
                push_variables.push(w[1]);
                push_variable = Some(w[2]);
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if count >= 5 => {
                chains.push((w[3], Some(w[4])));
                chained.insert(w[2], w[1]);
            }
            OP_COOPERATIVE_MATRIX_LOAD if count >= 5 => {
                matrices.push((w[3], boundary(&w[6.min(count)..])));
            }
            OP_COOPERATIVE_MATRIX_STORE if count >= 4 => {
                matrices.push((w[1], boundary(&w[5.min(count)..])));
            }
            OP_LOAD if count >= 4 => {
                chains.push((w[3], None));
            }
            OP_VARIABLE if count >= 4 && w[3] == STORAGE_WORKGROUP => {
                workgroup.push(w[1]);
            }
            OP_VARIABLE if count >= 4 => {
                variables.insert(w[2], (w[1], w[3]));
            }
            OP_TYPE_INT
            | OP_TYPE_FLOAT
            | OP_TYPE_BOOL
            | OP_TYPE_VECTOR
            | OP_TYPE_MATRIX
            | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_STRUCT
                if count >= 2 =>
            {
                types.insert(w[1], (op, w[2..].to_vec()));
            }
            OP_MEMBER_DECORATE if count >= 5 && w[3] == DECORATION_OFFSET => {
                offsets.entry(w[1]).or_default().push((w[2], w[4]));
            }
            _ => {}
        }
        i = end;
    }

    let graph = Graph {
        types: &types,
        strides: &strides,
        constants: &constants,
        offsets: &offsets,
    };
    let shared = workgroup.iter().try_fold(0u32, |end, pointer| {
        let ty = *pointers.get(pointer)?;
        let at = end.checked_next_multiple_of(align_of(ty, &graph, 0)?)?;
        at.checked_add(size_of(ty, &graph, 0)?)
    });
    let shared = shared.ok_or(Malformed::Workgroup)?;
    for (pointer, needs) in matrices {
        // (a pointer of no access chain is not read, and keeps none)
        let element = chained.get(&pointer).and_then(|ty| pointers.get(ty));
        let keeps = element.and_then(|&ty| align_of(ty, &graph, 0)).unwrap_or(0);
        if keeps < needs {
            return Err(Malformed::Matrix { needs, keeps });
        }
    }
    let bindings = highest.map_or(0, |h| h + 1);
    let mut used = vec![false; bindings as usize];
    let mut writable = vec![false; bindings as usize];
    let mut stride = vec![0; bindings as usize];
    let mut fire_at: Option<(u32, u32, u32)> = None;
    let segments = bound
        .iter()
        .filter(|&&(variable, binding)| binding < 64 && segment_names.contains(&variable))
        .fold(0u64, |mask, &(_, binding)| mask | 1 << binding);
    let rooms = bound
        .iter()
        .filter(|&&(variable, binding)| binding < 64 && room_names.contains(&variable))
        .fold(0u64, |mask, &(_, binding)| mask | 1 << binding);
    for &(variable, binding) in &bound {
        let var = variables.get(&variable).copied();
        let storage = var.is_none_or(|(pointer, class)| {
            class == STORAGE_STORAGE_BUFFER
                || (class == STORAGE_UNIFORM
                    && pointers
                        .get(&pointer)
                        .is_some_and(|block| buffer_blocks.contains(block)))
        });
        let uniform = var.and_then(|(pointer, class)| {
            let block = *pointers.get(&pointer)?;
            (class == STORAGE_UNIFORM && blocks.contains(&block)).then_some(block)
        });
        if let Some(block) = uniform {
            let bytes = size_of(block, &graph, 0).ok_or(Malformed::Fire { binding })?;
            if fire_at.is_some() {
                return Err(Malformed::Fire { binding });
            }
            fire_at = Some((variable, binding, bytes));
            used[binding as usize] = true;
            continue;
        }
        if !storage {
            return Err(Malformed::NotStorage { binding });
        }
        used[binding as usize] = true;
        stride[binding as usize] = var
            .and_then(|(pointer, _)| types.get(pointers.get(&pointer)?)?.1.first())
            .and_then(|array| strides.get(array)?.0)
            .unwrap_or(0);
        if !non_writable.contains(&variable) {
            writable[binding as usize] = true;
        }
    }

    let push = if push_variables.is_empty() {
        None
    } else {
        push_block(words, &pointers, &offsets)
    };
    let push_bytes = push
        .and_then(|block| size_of(block, &graph, 0))
        .unwrap_or(0);

    // The members a variable's chains reach; every member where one loads it
    // whole.
    let members = |variable: u32, all: usize| -> Vec<u32> {
        let mut reached: Vec<u32> = Vec::new();
        for &(base, index) in &chains {
            if base != variable {
                continue;
            }
            match index.and_then(|id| constants.get(&id)) {
                Some(&member) => reached.push(member),
                None => reached.extend(0..all as u32),
            }
        }
        reached.sort_unstable();
        reached.dedup();
        reached
    };
    // The fire block's fields lie as the push block's; a module that reads
    // every scalar from the fire block keeps no push block, and the fire
    // block's own struct gives them.
    let fire_struct = fire_at.and_then(|(variable, _, _)| {
        variables
            .get(&variable)
            .and_then(|&(pointer, _)| pointers.get(&pointer).copied())
    });
    let fire = match (fire_at, push.or(fire_struct)) {
        (Some((variable, binding, bytes)), Some(block)) => {
            let layout = offsets.get(&block).cloned().unwrap_or_default();
            let (_, fields) = types.get(&block).cloned().unwrap_or((0, Vec::new()));
            let pushed = push_variable.map_or_else(Vec::new, |v| members(v, fields.len()));
            let words = members(variable, fields.len())
                .into_iter()
                .filter(|member| !pushed.contains(member))
                .map(|member| {
                    let at = layout
                        .iter()
                        .find(|&&(m, _)| m == member)
                        .map(|&(_, at)| at)
                        .ok_or(Malformed::Fire { binding })?;
                    let ty = *fields
                        .get(member as usize)
                        .ok_or(Malformed::Fire { binding })?;
                    let len = size_of(ty, &graph, 0).ok_or(Malformed::Fire { binding })?;
                    Ok((at, len))
                })
                .collect::<Result<Vec<_>, Malformed>>()?;
            Some(Fire {
                binding,
                bytes,
                words,
            })
        }
        (Some((_, binding, _)), None) => return Err(Malformed::Fire { binding }),
        (None, _) => None,
    };

    Ok(Declared {
        local: local.ok_or(Malformed::NoLocalSize)?,
        shared,
        bindings,
        used,
        writable,
        stride,
        push_bytes,
        fire,
        segments,
        rooms,
    })
}

fn push_block(
    words: &[u32],
    pointers: &HashMap<u32, u32>,
    offsets: &HashMap<u32, Vec<(u32, u32)>>,
) -> Option<u32> {
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if count == 0 {
            return None;
        }
        let end = i.checked_add(count)?;
        if end > words.len() {
            return None;
        }
        if op == OP_TYPE_POINTER && count >= 4 && words[i + 2] == STORAGE_PUSH_CONSTANT {
            let block = pointers.get(&words[i + 1]).copied()?;
            if offsets.contains_key(&block) {
                return Some(block);
            }
        }
        i = end;
    }
    None
}

struct Graph<'a> {
    types: &'a HashMap<u32, (u32, Vec<u32>)>,
    strides: &'a HashMap<u32, (Option<u32>, Option<u32>)>,
    constants: &'a HashMap<u32, u32>,
    offsets: &'a HashMap<u32, Vec<(u32, u32)>>,
}

const MAX_TYPE_DEPTH: u32 = 32;

fn size_of(ty: u32, graph: &Graph<'_>, depth: u32) -> Option<u32> {
    if depth > MAX_TYPE_DEPTH {
        return None;
    }
    let (op, operands) = graph.types.get(&ty)?;
    match *op {
        OP_TYPE_BOOL => Some(4),
        OP_TYPE_INT | OP_TYPE_FLOAT => Some(operands.first()?.div_ceil(8)),
        OP_TYPE_VECTOR => {
            let element = size_of(*operands.first()?, graph, depth + 1)?;
            element.checked_mul(*operands.get(1)?)
        }
        OP_TYPE_MATRIX => {
            let columns = *operands.get(1)?;
            let stride = graph
                .strides
                .get(&ty)
                .and_then(|s| s.1)
                .or_else(|| size_of(*operands.first()?, graph, depth + 1))?;
            stride.checked_mul(columns)
        }
        OP_TYPE_ARRAY => {
            let length = *graph.constants.get(operands.get(1)?)?;
            let stride = graph
                .strides
                .get(&ty)
                .and_then(|s| s.0)
                .or_else(|| size_of(*operands.first()?, graph, depth + 1))?;
            stride.checked_mul(length)
        }
        OP_TYPE_RUNTIME_ARRAY => None,
        OP_TYPE_STRUCT => {
            let members = graph.offsets.get(&ty)?;
            let mut total = 0u32;
            for &(member, at) in members {
                let member_ty = *operands.get(member as usize)?;
                let size = size_of(member_ty, graph, depth + 1)?;
                total = total.max(at.checked_add(size)?);
            }
            Some(total)
        }
        _ => None,
    }
}

/// The alignment of a scalar, a vector or an array of them in the standard
/// storage buffer layout.
fn align_of(ty: u32, graph: &Graph<'_>, depth: u32) -> Option<u32> {
    if depth > MAX_TYPE_DEPTH {
        return None;
    }
    let (op, operands) = graph.types.get(&ty)?;
    match *op {
        OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT => size_of(ty, graph, depth),
        OP_TYPE_VECTOR => {
            let element = size_of(*operands.first()?, graph, depth + 1)?;
            element.checked_mul(operands.get(1)?.next_power_of_two())
        }
        OP_TYPE_ARRAY => align_of(*operands.first()?, graph, depth + 1),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shipped_module_binds_storage_buffers_only() {
        assert!(!backend_gpu::kernels_slang::SPIRV.is_empty());
        for (key, ..) in backend_gpu::kernels_slang::SPIRV {
            let code = backend_gpu::kernels_slang::spirv(key).expect("a key of the table");
            let words = words(code).unwrap_or_else(|why| panic!("{key}: {why}"));
            declared(&words).unwrap_or_else(|why| panic!("{key}: {why}"));
        }
    }

    /// A module that stores a cooperative matrix into a workgroup array, the
    /// store stating 16 bytes, is refused where the array is of floats and
    /// read where it is of four: nothing else holds the array's start to 16.
    #[test]
    fn a_matrix_is_stored_where_an_array_s_elements_keep_its_boundary() {
        let module = |element: u32, stated: &[u32]| {
            let mut words = vec![MAGIC, 0x0001_0600, 0, 20, 0];
            let mut put = |op: u32, operands: &[u32]| {
                words.push((operands.len() as u32 + 1) << 16 | op);
                words.extend(operands);
            };
            put(OP_EXECUTION_MODE, &[19, MODE_LOCAL_SIZE, 32, 4, 1]);
            put(OP_TYPE_FLOAT, &[1, 32]);
            put(OP_TYPE_VECTOR, &[2, 1, 4]);
            put(OP_TYPE_INT, &[3, 32, 0]);
            put(OP_CONSTANT, &[3, 4, 256]);
            put(OP_TYPE_ARRAY, &[5, element, 4]);
            put(OP_TYPE_POINTER, &[6, STORAGE_WORKGROUP, 5]);
            put(OP_TYPE_POINTER, &[7, STORAGE_WORKGROUP, element]);
            put(OP_VARIABLE, &[6, 8, STORAGE_WORKGROUP]);
            put(OP_ACCESS_CHAIN, &[7, 9, 8, 4]);
            let store = [&[9, 10, 11, 12], stated].concat();
            put(OP_COOPERATIVE_MATRIX_STORE, &store);
            declared(&words)
        };
        let refused = Err(Malformed::Matrix {
            needs: 16,
            keeps: 4,
        });
        for stated in [&[MEMORY_ALIGNED, 16][..], &[]] {
            assert_eq!(module(1, stated), refused);
            assert!(module(2, stated).is_ok(), "{:?}", module(2, stated));
        }
    }

    /// The scalar bytes a launch of the kernel catalog passes: each of its
    /// arguments that is no buffer is a word.
    fn scalar_bytes(pass: &poem_ir::LaunchPass) -> u32 {
        use poem_ir::LaunchArg as A;
        let words = pass.args.iter().filter(|arg| {
            matches!(
                arg,
                A::ConstU32(_)
                    | A::ConstI32(_)
                    | A::ConstF32(_)
                    | A::Attr { .. }
                    | A::Cols { .. }
                    | A::FirstElement { .. }
                    | A::Stride { .. }
                    | A::LiveRows
                    | A::BucketRows
                    | A::DeviceWindowPtr
                    | A::GridBase { .. }
            )
        });
        4 * u32::try_from(words.count()).unwrap_or(u32::MAX)
    }

    /// The catalog's RMS norm (`fused.rmsnorm`, Vulkan's and wgpu's), plain,
    /// grouped and unscaled, passes the scalars its module declares, and its
    /// runs past the 65,535 workgroups one axis launches ride y: 64 rows of
    /// 8 heads, and 4,095 rows of 32 (a text encoder's queries at a top of
    /// 4,096, 131,040 runs).
    #[test]
    fn the_catalog_s_rms_norm_passes_its_module_s_scalars_and_folds_past_one_axis() {
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::BoundAttr;
        const HEAD: u32 = 128;
        for target in ["vulkan", "wgpu"] {
            let spec = poem_compiler::kernels::builtin_specs(target)
                .iter()
                .find(|spec| spec.symbol == "fused.rmsnorm")
                .unwrap_or_else(|| panic!("{target}'s catalog has no `fused.rmsnorm`"));
            let poem_ir::KernelImpl::PoemConfigure(configure) = &spec.impl_ else {
                panic!("{target}'s `fused.rmsnorm` is laid by no `configure`");
            };
            for (axis, weight) in [("per_head", true), ("grouped", true), ("per_head", false)] {
                for (rows, heads) in [(64u32, 8u32), (4095, 32)] {
                    let mut call = CallSnapshot {
                        symbol: spec.symbol.clone(),
                        bucket_rows: rows,
                        ..CallSnapshot::default()
                    };
                    call.cols.insert("x".into(), heads * HEAD);
                    call.dtypes.insert("x".into(), poem_ir::Dtype::Bf16);
                    if weight {
                        call.dtypes.insert("weight".into(), poem_ir::Dtype::Bf16);
                    }
                    call.attrs
                        .insert("axis".into(), BoundAttr::Str(axis.into()));
                    call.attrs.insert("head_dim".into(), BoundAttr::U32(HEAD));
                    call.attrs.insert("group_dim".into(), BoundAttr::U32(HEAD));
                    let dev = DevSnapshot {
                        target: target.into(),
                        ..DevSnapshot::default()
                    };
                    let case = format!("{target}, {axis}, weight {weight}, {rows} rows of {heads}");
                    let plan = eval_configure_variants(configure, &call, &dev)
                        .unwrap_or_else(|why| panic!("{case}: {why}"))
                        .unwrap_or_else(|| panic!("{case}: the catalog lays no launch"));
                    for op in &plan.passes {
                        let poem_ir::PassOp::Launch(pass) = op else {
                            continue;
                        };
                        let key = backend_gpu::kernels_slang::key(
                            &pass.entry,
                            backend_gpu::kernels_slang::Tier::Baseline,
                        )
                        .unwrap_or_else(|| panic!("{case}: no module of `{}`", pass.entry));
                        let code = backend_gpu::kernels_slang::spirv(key)
                            .unwrap_or_else(|| panic!("{case}: no SPIR-V of `{key}`"));
                        let module = declared(&words(code).unwrap()).unwrap();
                        let declares = module
                            .fire
                            .as_ref()
                            .map_or(0, |fire| fire.bytes)
                            .max(module.push_bytes);
                        assert_eq!(
                            scalar_bytes(pass),
                            declares,
                            "{case}: `{}` passes the bytes of scalars its module declares",
                            pass.entry
                        );
                        assert!(
                            pass.grid.iter().all(|&groups| groups <= 65_535),
                            "{case}: `{}` launches {:?} workgroups",
                            pass.entry,
                            pass.grid
                        );
                        let runs = rows * heads;
                        assert!(
                            pass.grid[0] * pass.grid[1] >= runs,
                            "{case}: `{}` launches {:?} workgroups for {runs} runs",
                            pass.entry,
                            pass.grid
                        );
                    }
                }
            }
        }
    }
}
