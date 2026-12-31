use poem_compiler::CompiledModel;
use poem_ir::{
    ClassSet, Def, Dim, Dtype, GeomKind, InputAxis, InputDecl, LaneClass, LaneClasses,
    Operands as _, OutputDecl, RuntimeInput, Selection, Trace, Ty, ValueId,
};

/// A guest input as a fire lands it: `width` values of `dtype` per lane, row or voxel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seat {
    pub id: u32,
    pub axis: InputAxis,
    pub width: u32,
    pub dtype: Dtype,
}

impl Seat {
    #[must_use]
    pub fn per_lane(&self) -> bool {
        self.axis == InputAxis::Lane
    }

    #[must_use]
    pub fn voxel(&self) -> bool {
        self.axis == InputAxis::Voxel
    }

    #[must_use]
    pub fn row_bytes(&self) -> u64 {
        u64::from(self.width) * poem_compiler::arena::elem_bytes(self.dtype).unwrap_or(0)
    }
}

/// A merge over a guest input, landed in the merge's column before the walk.
#[derive(Debug, Clone, Copy)]
pub struct MergedInput {
    pub merge: ValueId,
    pub seat: Seat,
    pub select: Selection,
}

#[derive(Debug, Clone, Default)]
pub struct Feeds {
    pub inputs: Vec<(Seat, ClassSet)>,
    /// Each selection a value reads packing tables of, and where its group
    /// bounds are read at a grid, at that grid too.
    pub selections: Vec<crate::fire::PackingKey>,
    /// The (query, key) packings a stated attention mask is staged for: those
    /// an attention the model states a mask on reads.
    pub ragged: Vec<(Selection, Selection)>,
    pub merged: Vec<MergedInput>,
    /// Merges over a runtime input no fire can land.
    pub unlanded: Vec<ValueId>,
    /// Each division of the voxel grid's extents a node reads group bounds
    /// at (`GeomKind::GroupIndptrAt`), beside the guard of a node reading
    /// them: the lanes that node runs over carry clips it divides alone
    /// ([`Feeds::check_clips`]).
    pub bounds_at: Vec<([u32; 3], poem_ir::Guard)>,
}

impl Feeds {
    #[must_use]
    pub fn of(trace: &Trace, compiled: &CompiledModel) -> Feeds {
        let mut feeds = Feeds::default();
        for (at, decl) in trace.values.iter().enumerate() {
            let Def::Input(input) = &decl.def else {
                continue;
            };
            match *input {
                RuntimeInput::Guest {
                    id,
                    axis,
                    width,
                    dtype,
                } => {
                    let seat = Seat {
                        id,
                        axis,
                        width,
                        dtype,
                    };
                    let readers = reader_classes(trace, compiled, ValueId(at as u32));
                    feeds.inputs.push((seat, readers));
                }
                RuntimeInput::RowPermutation { select }
                | RuntimeInput::Geometry {
                    kind: GeomKind::GroupIndptr { select } | GeomKind::LaneIndptr { select },
                    ..
                } if !feeds
                    .selections
                    .contains(&crate::fire::PackingKey::of(select)) =>
                {
                    feeds.selections.push(crate::fire::PackingKey::of(select));
                }
                RuntimeInput::Geometry {
                    kind: GeomKind::GroupIndptrAt { select, down },
                } => {
                    let key = crate::fire::PackingKey {
                        select,
                        down: Some(down),
                    };
                    if !feeds.selections.contains(&key) {
                        feeds.selections.push(key);
                    }
                }
                _ => {}
            }
        }
        for (at, decl) in trace.values.iter().enumerate() {
            let Def::Merge(arms) = &decl.def else {
                continue;
            };
            for (arm, guard) in arms {
                let Def::Input(input) = &trace.values[arm.0 as usize].def else {
                    continue;
                };
                let seat = match *input {
                    RuntimeInput::Guest { id, axis, .. } if axis != InputAxis::Voxel => {
                        feeds.seat(id)
                    }
                    _ => None,
                };
                let (Some(seat), Some(select)) = (seat, Selection::of(guard)) else {
                    feeds.unlanded.push(ValueId(at as u32));
                    continue;
                };
                let readers = reader_classes(trace, compiled, ValueId(at as u32));
                if let Some((_, classes)) = feeds.inputs.iter_mut().find(|(s, _)| s.id == seat.id) {
                    for class in readers.iter() {
                        if select.holds(compiled.classes.classes[class].word()) {
                            classes.insert(class);
                        }
                    }
                }
                feeds.merged.push(MergedInput {
                    merge: ValueId(at as u32),
                    seat,
                    select,
                });
            }
        }
        let packing = |id: ValueId| match trace.values.get(id.0 as usize).map(|decl| &decl.def) {
            Some(Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptr { select },
                ..
            })) => Some(*select),
            _ => None,
        };
        for node in &trace.nodes {
            if let poem_ir::Operation::Attn(poem_ir::Attn::Ragged {
                q_indptr,
                kv_indptr,
                mask: poem_ir::RaggedMask::Stated,
                ..
            }) = &node.op
                && let (Some(q), Some(kv)) = (packing(*q_indptr), packing(*kv_indptr))
                && !feeds.ragged.contains(&(q, kv))
            {
                feeds.ragged.push((q, kv));
            }
            let mut read = Vec::new();
            node.op.inputs(&mut read);
            for value in read {
                if let Some(Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::GroupIndptrAt { down, .. },
                })) = trace.values.get(value.0 as usize).map(|decl| &decl.def)
                {
                    let read = (*down, node.guard.clone());
                    if !feeds.bounds_at.contains(&read) {
                        feeds.bounds_at.push(read);
                    }
                }
            }
        }
        feeds
    }

    /// Refuses a fire a clip of which a grid its lane's nodes read group
    /// bounds at does not divide (each extent divided by its `down`): their
    /// rows there are exact only on a clip `down` divides. A lane no such
    /// node runs over (another reading's under the same selection) packs
    /// them unread. `boxes` gives each lane's clips by its source.
    ///
    /// # Errors
    ///
    /// [`crate::fire::Fault::IndivisibleClip`], naming the lane, its clip
    /// and the division.
    pub fn check_clips(
        &self,
        lanes: &[crate::fire::LaneRow],
        boxes: &dyn Fn(u32) -> Vec<[u32; 3]>,
    ) -> Result<(), crate::fire::Fault> {
        for row in lanes.iter().filter(|row| row.voxels > 0) {
            for (down, guard) in &self.bounds_at {
                if !guard.holds(row.word) {
                    continue;
                }
                for extent in boxes(row.source) {
                    if (0..3).any(|a| extent[a] % down[a].max(1) != 0) {
                        return Err(crate::fire::Fault::IndivisibleClip {
                            lane: row.source,
                            extent,
                            down: *down,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Refuses a lane that keeps no state and states an attention mask
    /// (`states`, by its source) where no attention of the model reads one.
    /// Where one does, a lane it takes no query of keeps its rows as they
    /// are: a pass states one mask for every lane of it.
    ///
    /// # Errors
    ///
    /// [`crate::fire::Fault::MaskUnread`], naming the lane.
    pub fn check_group_masks(
        &self,
        lanes: &[crate::fire::LaneRow],
        states: impl Fn(u32) -> bool,
    ) -> Result<(), crate::fire::Fault> {
        let unread = (lanes.iter().map(|row| row.source))
            .find(|&lane| self.ragged.is_empty() && states(lane));
        match unread {
            Some(lane) => Err(crate::fire::Fault::MaskUnread { lane }),
            None => Ok(()),
        }
    }

    #[must_use]
    pub fn seat(&self, id: u32) -> Option<Seat> {
        self.inputs
            .iter()
            .find(|(seat, _)| seat.id == id)
            .map(|(seat, _)| *seat)
    }

    #[must_use]
    pub fn readers(&self, id: u32) -> Option<&ClassSet> {
        self.inputs
            .iter()
            .find(|(seat, _)| seat.id == id)
            .map(|(_, readers)| readers)
    }

    /// The seats a fire stages per lane or per row; the voxel inputs land in
    /// the fire's one voxel rectangle.
    #[must_use]
    pub fn seats(&self) -> Vec<Seat> {
        self.inputs
            .iter()
            .map(|(seat, _)| *seat)
            .filter(|seat| !seat.voxel())
            .collect()
    }

    #[must_use]
    pub fn decls(&self, trace: &Trace, compiled: &CompiledModel) -> Vec<InputDecl> {
        let table = &compiled.classes;
        trace
            .inputs
            .iter()
            .enumerate()
            .filter_map(|(id, named)| {
                let (seat, readers) = self
                    .inputs
                    .iter()
                    .find(|(seat, _)| seat.id as usize == id)?;
                Some(InputDecl {
                    name: named.name.clone(),
                    axis: seat.axis,
                    width: seat.width,
                    dtype: seat.dtype,
                    rows: named.rows,
                    grid: named.grid,
                    mask: table.mask,
                    readers: readers
                        .iter()
                        .flat_map(|class| table.classes[class].words.iter().copied())
                        .collect(),
                })
            })
            .collect()
    }
}

#[must_use]
pub fn reader_classes(trace: &Trace, compiled: &CompiledModel, value: ValueId) -> ClassSet {
    let mut inputs: Vec<ValueId> = Vec::new();
    let mut readers: Vec<u32> = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        inputs.clear();
        node.op.inputs(&mut inputs);
        if inputs.contains(&value) {
            readers.push(u32::try_from(at).unwrap_or(u32::MAX));
        }
    }
    let mut classes = ClassSet::default();
    for region in compiled.template() {
        if !region.nodes.clone().any(|node| readers.contains(&node)) {
            continue;
        }
        for class in region.mask.iter() {
            classes.insert(class);
        }
    }
    classes
}

/// An output as the classes in `classes` write it: its values a layer after
/// another (one when it is not written per layer), and the grid laying out a
/// voxel output's own clips.
#[derive(Debug, Clone)]
pub struct ClassOutput {
    pub decl: OutputDecl,
    pub values: Vec<ValueId>,
    pub grid: Option<ValueId>,
    pub classes: ClassSet,
}

/// Whether a lane of `class` is read at its own rows
/// ([`poem_ir::rows_lie_in_place`]).
#[must_use]
pub fn rows_in_place(outputs: &[ClassOutput], class: usize) -> bool {
    poem_ir::rows_lie_in_place(
        (outputs.iter())
            .filter(|out| out.classes.contains(class))
            .map(|out| &out.decl),
    )
}

/// Every output by the classes writing it. Classes writing the same values
/// of a name share one; a name written at several layers stacks them. A
/// width the load states is read at its `context` (the keys a lane of the
/// load may hold, [`Dim::ContextTimes`]) and its `page_size` (the context's
/// pages, [`Dim::ContextPages`]).
pub fn class_outputs(
    trace: &Trace,
    compiled: &CompiledModel,
    context: u32,
    page_size: u32,
) -> Result<Vec<ClassOutput>, String> {
    // A class whose words all set two values of one switch is no lane's.
    let table = &compiled.classes;
    let landed = ClassSet::of((0..table.classes.len()).filter(|&class| {
        table.classes[class]
            .words
            .iter()
            .any(|&word| one_value_a_switch(&trace.facts, word))
    }));
    let mut outs: Vec<ClassOutput> = Vec::new();
    let mut names: Vec<&str> = Vec::new();
    for output in &trace.outputs {
        if !names.contains(&output.name.as_str()) {
            names.push(&output.name);
        }
    }
    for name in names {
        let records: Vec<(&poem_ir::Output, ClassSet)> = trace
            .outputs
            .iter()
            .filter(|output| output.name == name)
            .map(|output| (output, computing_classes(trace, compiled, output.value)))
            .collect();
        for class in landed.iter() {
            let mine: Vec<&poem_ir::Output> = records
                .iter()
                .filter(|(_, writers)| writers.contains(class))
                .map(|(output, _)| *output)
                .collect();
            let Some(first) = mine.first() else {
                continue;
            };
            let values: Vec<ValueId> = mine.iter().map(|output| output.value).collect();
            if let Some(out) = outs
                .iter_mut()
                .find(|out| out.decl.name == name && out.values == values)
            {
                out.classes.insert(class);
                continue;
            }
            let decl = output_decl(trace, name, &values, &mine, context, page_size)?;
            outs.push(ClassOutput {
                decl,
                values,
                grid: first.grid,
                classes: ClassSet::of([class]),
            });
        }
    }
    Ok(outs)
}

fn output_decl(
    trace: &Trace,
    name: &str,
    values: &[ValueId],
    outputs: &[&poem_ir::Output],
    context: u32,
    page_size: u32,
) -> Result<OutputDecl, String> {
    let shape = |value: ValueId| match trace.values.get(value.0 as usize).map(|decl| &decl.ty) {
        Some(Ty::Tensor { shape, dtype }) => Ok((shape.first().copied(), *dtype)),
        _ => Err(format!("output `{name}` reads out no tensor")),
    };
    let (first, dtype) = shape(values[0])?;
    // A row as wide as the load makes it: `runs` runs of its context, or
    // its context's pages; stated as the runs it is.
    let context_runs =
        |value: ValueId| match trace.values.get(value.0 as usize).map(|decl| &decl.ty) {
            Some(Ty::Tensor { shape, .. }) => match shape[..] {
                [_, Dim::ContextTimes(runs)] => Some((runs, context)),
                [_, Dim::ContextPages] => Some((1, context.div_ceil(page_size.max(1)))),
                _ => None,
            },
            _ => None,
        };
    let width_of = |value: ValueId| match context_runs(value) {
        Some((runs, run)) => Ok(u64::from(runs) * u64::from(run)),
        None => crate::store::kv::width_of(trace, value)
            .map_err(|why| format!("output `{name}`: {why}")),
    };
    let width = width_of(values[0])?;
    for value in &values[1..] {
        let width_here = width_of(*value)?;
        if shape(*value)? != (first, dtype) || width_here != width {
            return Err(format!(
                "output `{name}` is written at {} layers in different shapes",
                values.len()
            ));
        }
    }
    let axis = match first {
        Some(Dim::Lanes | Dim::LanesPlus(_) | Dim::Capturing) => InputAxis::Lane,
        Some(Dim::Voxels | Dim::VoxelsScaled(..)) => InputAxis::Voxel,
        Some(Dim::Tokens | Dim::TokensTimes(_) | Dim::Readouts) => InputAxis::Row,
        other => {
            return Err(format!(
                "output `{name}` lies along {other:?}, no lane, row or voxel"
            ));
        }
    };
    let layers = if values.len() > 1 {
        if axis != InputAxis::Lane {
            return Err(format!(
                "output `{name}` is written per layer along {axis:?}; only a lane output stacks \
                 its layers"
            ));
        }
        u32::try_from(values.len()).unwrap_or(u32::MAX)
    } else {
        0
    };
    // How one entry factors: every layer's write states the same, and the
    // runs multiply to the width.
    let planes = match context_runs(values[0]) {
        Some((runs, run)) => vec![runs, run],
        None => outputs
            .first()
            .map(|output| output.planes.clone())
            .unwrap_or_default(),
    };
    if context_runs(values[0]).is_none() && outputs.iter().any(|output| output.planes != planes) {
        return Err(format!(
            "output `{name}` is written at different planes by its layers"
        ));
    }
    if !planes.is_empty() && planes.iter().map(|&p| u64::from(p)).product::<u64>() != width {
        return Err(format!(
            "output `{name}` states its {width} values an entry as planes {planes:?}, whose \
             product differs"
        ));
    }
    // An output pooled from a lane's first row or from all of them is computed over every
    // row of the lane: the lane's last fire holds them all, so its pass is never cut.
    let tail = if values.iter().any(|value| pools_whole_lanes(trace, *value)) {
        u32::MAX
    } else {
        values
            .iter()
            .filter_map(|value| observed(trace, *value))
            .max()
            .unwrap_or(0)
    };
    Ok(OutputDecl {
        name: name.to_string(),
        axis,
        width: u32::try_from(width).map_err(|_| format!("output `{name}` is {width} wide"))?,
        dtype,
        layers,
        readout: first == Some(Dim::Readouts),
        tail,
        planes,
    })
}

fn one_value_a_switch(facts: &poem_ir::Facts, word: u64) -> bool {
    facts.switches.iter().all(|decl| {
        facts
            .table
            .iter()
            .enumerate()
            .filter(|(bit, fact)| {
                matches!(fact, poem_ir::Fact::Switch { name, .. } if *name == decl.name)
                    && word & (1 << bit) != 0
            })
            .count()
            <= 1
    })
}

/// The classes whose nodes compute `value`, or an arm of it.
fn computing_classes(trace: &Trace, compiled: &CompiledModel, value: ValueId) -> ClassSet {
    match trace.values.get(value.0 as usize).map(|decl| &decl.def) {
        Some(Def::Op(node)) => compiled
            .classes
            .node_mask
            .get(*node as usize)
            .cloned()
            .unwrap_or_default(),
        Some(Def::Merge(_)) => match compiled.classes.arms_of(value) {
            Some(arms) => ClassSet::of(
                arms.iter()
                    .enumerate()
                    .filter(|(_, arm)| arm.is_some())
                    .map(|(class, _)| class),
            ),
            None => ClassSet::default(),
        },
        _ => ClassSet::default(),
    }
}

/// Whether `value` is made from a [`poem_ir::Gather::SegmentPool`] of a lane's first row or
/// mean, which a piece of a cut pass would compute over its own rows alone. A pool of each
/// lane's last row is not: a causal model's last piece holds it, its context in the kv the
/// earlier pieces wrote. (A bidirectional model's pass is not cut at all: its lanes are wide.)
fn pools_whole_lanes(trace: &Trace, value: ValueId) -> bool {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![value];
    let mut inputs = Vec::new();
    while let Some(value) = stack.pop() {
        if !seen.insert(value) {
            continue;
        }
        match trace.values.get(value.0 as usize).map(|decl| &decl.def) {
            Some(Def::Op(node)) => {
                let Some(node) = trace.nodes.get(*node as usize) else {
                    continue;
                };
                if let poem_ir::Operation::Gather(poem_ir::Gather::SegmentPool {
                    pooling, ..
                }) = node.op
                {
                    if pooling != poem_ir::Pooling::Last {
                        return true;
                    }
                    continue;
                }
                inputs.clear();
                node.op.inputs(&mut inputs);
                stack.extend_from_slice(&inputs);
            }
            Some(Def::Merge(arms)) => stack.extend(arms.iter().map(|(arm, _)| *arm)),
            _ => {}
        }
    }
    false
}

/// The rows a score capture `value` (or its gather across ranks) observes.
fn observed(trace: &Trace, value: ValueId) -> Option<u32> {
    let Def::Op(node) = trace.values.get(value.0 as usize)?.def else {
        return None;
    };
    match trace.nodes.get(node as usize)?.op {
        poem_ir::Operation::Attn(poem_ir::Attn::ScoreCapture { observe, .. }) => Some(observe),
        poem_ir::Operation::Collective(poem_ir::Collective::AllGather { x, .. }) => {
            observed(trace, x)
        }
        _ => None,
    }
}

/// The token patch each class cuts its clips by, `None` for one that reads
/// no token grid. A program's readings each have their own: a denoiser's
/// patches beside its decoder's single latents.
#[must_use]
pub fn token_patches(trace: &Trace, classes: &poem_ir::ClassTable) -> Vec<Option<[u32; 3]>> {
    let mut patches = vec![None; classes.classes.len()];
    let mut reads = Vec::new();
    for (node, mask) in trace.nodes.iter().zip(&classes.node_mask) {
        reads.clear();
        node.op.inputs(&mut reads);
        for read in &reads {
            if let Def::Input(RuntimeInput::TokenGrid { p }) = trace.values[read.0 as usize].def {
                for class in mask.iter() {
                    patches[class].get_or_insert(p);
                }
            }
        }
    }
    patches
}

/// Each class's first read of a clip's own grid or rows (the voxel grid or
/// a voxel input), by value, where it reads one. The token grid is not one:
/// token rows read their cells off it whether or not a lane carries a clip.
#[must_use]
pub fn clip_reads(trace: &Trace, classes: &poem_ir::ClassTable) -> Vec<Option<u32>> {
    let mut first = vec![None; classes.classes.len()];
    let mut reads = Vec::new();
    for (node, mask) in trace.nodes.iter().zip(&classes.node_mask) {
        reads.clear();
        node.op.inputs(&mut reads);
        for read in &reads {
            let clip = matches!(
                trace.values[read.0 as usize].def,
                Def::Input(
                    RuntimeInput::Grid
                        | RuntimeInput::Guest {
                            axis: InputAxis::Voxel,
                            ..
                        }
                )
            );
            if clip {
                for class in mask.iter() {
                    first[class].get_or_insert(read.0);
                }
            }
        }
    }
    first
}

#[must_use]
pub fn lane_classes(
    trace: &Trace,
    compiled: &CompiledModel,
    outputs: &[ClassOutput],
) -> LaneClasses {
    let kv = classes_reading(trace, compiled, |def| {
        matches!(def, Def::Cache(row) if matches!(
            trace.caches.get(*row as usize),
            Some(poem_ir::CacheRow::Kv { .. })
        ))
    });
    let state = classes_reading(trace, compiled, |def| {
        matches!(def, Def::Cache(row) if matches!(
            trace.caches.get(*row as usize),
            Some(poem_ir::CacheRow::State { .. })
        ))
    });
    let windowed = classes_reading(trace, compiled, |def| {
        matches!(def, Def::Cache(row) if matches!(
            trace.caches.get(*row as usize),
            Some(poem_ir::CacheRow::Kv { window: Some(_), .. })
        ))
    });
    let groups = poem_compiler::frames::groups(trace);
    let mut frames = vec![None; compiled.classes.classes.len()];
    for group in (groups.iter().flatten().copied()).collect::<std::collections::BTreeSet<_>>() {
        let of = |def: &Def| match def {
            Def::Cache(row) => groups.get(*row as usize) == Some(&Some(group)),
            _ => false,
        };
        for class in classes_reading(trace, compiled, of).iter() {
            frames[class] = Some(group);
        }
    }
    let embeds = classes_reading(trace, compiled, |def| {
        matches!(def, Def::Input(RuntimeInput::Tokens))
    });
    let wide = classes_running(trace, compiled, |op| {
        matches!(
            op,
            poem_ir::Operation::Attn(poem_ir::Attn::Paged { causal: false, .. })
        )
    });
    let rowed = poem_ir::readout_rowed(trace);
    let paired = classes_running(trace, compiled, |op| {
        poem_ir::pairs_readouts(trace, &rowed, op)
    });
    let patches = token_patches(trace, &compiled.classes);
    // Each position table and the classes reading it: what bounds a lane of
    // them, and a pass its class reads whole (plbert's 512 rows).
    let tables: Vec<(u32, Option<u32>, ClassSet)> = (trace.position_tables().into_iter())
        .map(|(at, rows)| {
            let mut readers = ClassSet::default();
            for region in compiled.template() {
                if region.nodes.contains(&(at as u32)) {
                    for class in region.mask.iter() {
                        readers.insert(class);
                    }
                }
            }
            (rows, trace.position_read_less(at), readers)
        })
        .collect();
    let least = |class: usize| {
        let read = tables
            .iter()
            .filter(|(.., readers)| readers.contains(class));
        read.min_by_key(|(rows, ..)| *rows)
    };
    let positions = |class: usize| least(class).map(|(rows, ..)| *rows);
    // The most rows a token lane has, where its program states it, and what
    // its rows read of one another.
    let most: Vec<Option<u32>> = (compiled.classes.classes.iter().enumerate())
        .map(|(class, landed)| {
            (trace.token_rows.iter())
                .filter(|_| embeds.contains(class))
                .filter(|rows| landed.words.iter().any(|&word| rows.over.holds(word)))
                .filter_map(|rows| rows.most)
                .max()
        })
        .collect();
    let readings = trace.readings(&compiled.classes);
    let positions_less = |class: usize| least(class).and_then(|(_, less, _)| *less);
    // Each voxel class's own rows at the rung it was carved at: a class
    // reading a voxel input, or token patches of its clips.
    let voxels = classes_reading(trace, compiled, |def| {
        matches!(
            def,
            Def::Input(
                RuntimeInput::Guest {
                    axis: poem_ir::InputAxis::Voxel,
                    ..
                } | RuntimeInput::TokenGrid { .. }
            )
        )
    });
    let voxel_rows =
        poem_compiler::arena::voxel_ceilings(&compiled.voxel_growth, &voxels, compiled.max_voxels);
    let table = &compiled.classes;
    let reaches = match outputs.is_empty() {
        true => Vec::new(),
        false => poem_compiler::reach::reaches(trace),
    };
    LaneClasses {
        mask: table.mask,
        classes: table
            .classes
            .iter()
            .enumerate()
            .map(|(class, landed)| LaneClass {
                words: landed.words.clone(),
                reads_kv: kv.contains(class),
                reads_state: state.contains(class),
                recordless: !state.contains(class) && !windowed.contains(class),
                pageless: false,
                frames: frames[class],
                // A kv lane's rows are its tokens, though its class may read
                // others in their place (a speech prompt's encoder rows).
                embeds: embeds.contains(class) || kv.contains(class),
                wide: wide.contains(class),
                outputs: outputs
                    .iter()
                    .filter(|out| out.classes.contains(class))
                    .map(|out| out.decl.clone())
                    .collect(),
                patch: patches[class],
                voxel_rows: voxel_rows.get(class).copied().flatten(),
                positions: positions(class),
                positions_less: positions_less(class),
                tokens: engine::ports::token_rows(trace),
                most: most[class],
                whole: most[class].is_some()
                    || embeds.contains(class)
                        && readings[class]
                            .is_some_and(|reading| reading.whole != poem_ir::Whole::Cut),
                reads_out_whole: paired.contains(class),
                reaches: (outputs.iter())
                    .filter(|out| out.classes.contains(class))
                    .flat_map(|out| {
                        let mine = |reach: &&poem_ir::reach::Reach| {
                            out.values == [trace.outputs[reach.output as usize].value]
                        };
                        reaches
                            .iter()
                            .filter(mine)
                            .map(|reach| poem_ir::ClassReach {
                                output: out.decl.name.clone(),
                                reach: reach.clone(),
                            })
                    })
                    .collect(),
                fire_rows: None,
            })
            .collect(),
    }
}

/// Says of `classes`, `trace`'s, which read no row of the load's kv list
/// ([`poem_ir::LaneClass::pageless`]): those reading no kv row kept whole
/// and, where the load lays its windowed rows in that list too (its context
/// no longer than their window, `windows_listed`), none of these. Nor is one
/// that reads token ids over windows alone: a text ends with its context,
/// though every layer of it slides, and its pages are what holds it there.
/// A trace with no kv row pages nothing, and says nothing.
pub fn pageless(
    classes: &mut LaneClasses,
    trace: &Trace,
    compiled: &CompiledModel,
    windows_listed: bool,
) {
    let kv = |row: &poem_ir::CacheRow| matches!(row, poem_ir::CacheRow::Kv { .. });
    if !trace.caches.iter().any(kv) {
        return;
    }
    let held = classes_reading(
        trace,
        compiled,
        |def| matches!(def, Def::Cache(row) if trace.caches.get(*row as usize).is_some_and(kv)),
    );
    let text = classes_reading(trace, compiled, |def| {
        matches!(def, Def::Input(RuntimeInput::Tokens))
    });
    let listed = classes_reading(trace, compiled, |def| {
        matches!(def, Def::Cache(row) if matches!(
            trace.caches.get(*row as usize),
            Some(poem_ir::CacheRow::Kv { window, .. }) if window.is_none() || windows_listed
        ))
    });
    for (at, class) in classes.classes.iter_mut().enumerate() {
        class.pageless = !listed.contains(at) && !(held.contains(at) && text.contains(at));
    }
}

#[must_use]
pub fn classes_running(
    trace: &Trace,
    compiled: &CompiledModel,
    wanted: impl Fn(&poem_ir::Operation) -> bool,
) -> ClassSet {
    let mut classes = ClassSet::default();
    for region in compiled.template() {
        let runs = region.nodes.clone().any(|node| {
            trace
                .nodes
                .get(node as usize)
                .is_some_and(|node| wanted(&node.op))
        });
        if runs {
            for class in region.mask.iter() {
                classes.insert(class);
            }
        }
    }
    classes
}

#[must_use]
pub fn classes_reading(
    trace: &Trace,
    compiled: &CompiledModel,
    wanted: impl Fn(&Def) -> bool,
) -> ClassSet {
    let mut inputs: Vec<ValueId> = Vec::new();
    let mut readers: Vec<bool> = vec![false; trace.nodes.len()];
    for (at, node) in trace.nodes.iter().enumerate() {
        inputs.clear();
        node.op.inputs(&mut inputs);
        readers[at] = inputs.iter().any(|value| {
            trace
                .values
                .get(value.0 as usize)
                .is_some_and(|decl| wanted(&decl.def))
        });
    }
    let mut classes = ClassSet::default();
    for region in compiled.template() {
        if region
            .nodes
            .clone()
            .any(|node| readers.get(node as usize).copied().unwrap_or(false))
        {
            for class in region.mask.iter() {
                classes.insert(class);
            }
        }
    }
    classes
}

/// The classes running a region that writes `value`, or an arm of it.
#[must_use]
pub fn writer_classes(trace: &Trace, compiled: &CompiledModel, value: ValueId) -> ClassSet {
    if let Some(Def::Merge(arms)) = trace.values.get(value.0 as usize).map(|decl| &decl.def) {
        let mut classes = ClassSet::default();
        for (arm, _) in arms {
            for class in writer_classes(trace, compiled, *arm).iter() {
                classes.insert(class);
            }
        }
        return classes;
    }
    let mut outputs: Vec<ValueId> = Vec::new();
    let mut writers: Vec<u32> = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        outputs.clear();
        node.op.outputs(&mut outputs);
        if outputs.contains(&value) {
            writers.push(u32::try_from(at).unwrap_or(u32::MAX));
        }
    }
    let mut classes = ClassSet::default();
    for region in compiled.template() {
        if !region.nodes.clone().any(|node| writers.contains(&node)) {
            continue;
        }
        for class in region.mask.iter() {
            classes.insert(class);
        }
    }
    classes
}

/// The voxel inputs `trace` reads, by id, each staged at its own width and
/// element.
#[must_use]
pub fn voxel_inputs(trace: &Trace) -> Vec<Seat> {
    let mut inputs: Vec<Seat> = Vec::new();
    for decl in &trace.values {
        if let Def::Input(RuntimeInput::Guest {
            id,
            axis: InputAxis::Voxel,
            width,
            dtype,
        }) = decl.def
            && !inputs.iter().any(|seat| seat.id == id)
        {
            inputs.push(Seat {
                id,
                axis: InputAxis::Voxel,
                width,
                dtype,
            });
        }
    }
    inputs.sort_unstable_by_key(|seat| seat.id);
    inputs
}

/// The rows a voxel input's rectangle holds: the widest of the classes that
/// read it (`readers`, each class's voxel rows in `class_rows`), no more
/// than `most`. A fire carries no more rows than the least of its lanes'
/// classes, and an input is fed by a lane of a class reading it, so no fire
/// feeding it carries more. `most` where a class reading it states none, or
/// no class reads it (a channel may still feed it).
#[must_use]
pub fn reader_rows(
    readers: impl IntoIterator<Item = usize>,
    class_rows: &[Option<u64>],
    most: u64,
) -> u64 {
    (readers.into_iter())
        .map(|class| class_rows.get(class).copied().flatten())
        .try_fold(0, |widest, rows| Some(rows?.max(widest)))
        .filter(|&widest| widest > 0)
        .map_or(most, |widest| widest.min(most))
}

/// A voxel input as a store lays it: its seat, and the rows its rectangle
/// holds ([`reader_rows`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoxelRows {
    pub input: Seat,
    pub rows: u64,
}

impl VoxelRows {
    /// The bytes of its rows, each at its own width and element.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.rows.saturating_mul(self.input.row_bytes())
    }
}

/// Each voxel input the plan reads, by id, at the rows of the classes
/// reading it (`feeds`, [`Feeds::of`] the same plan).
#[must_use]
pub fn voxel_rows(trace: &Trace, compiled: &CompiledModel, feeds: &Feeds) -> Vec<VoxelRows> {
    let class_rows: Vec<Option<u64>> = (lane_classes(trace, compiled, &[]).classes.iter())
        .map(|class| class.voxel_rows)
        .collect();
    (voxel_inputs(trace).into_iter())
        .map(|input| {
            // (one entry a reading: it is read by all of theirs)
            let readers = (feeds.inputs.iter())
                .filter(|(seat, _)| seat.id == input.id)
                .flat_map(|(_, readers)| readers.iter());
            VoxelRows {
                input,
                rows: reader_rows(readers, &class_rows, u64::from(compiled.max_voxels)),
            }
        })
        .collect()
}

/// Each voxel input's id and the rows a fire of every class reading it
/// carries (`feeds`, [`Feeds::of`] the same plan): the fewest of theirs, for a
/// clip one reads another reads too.
#[must_use]
pub fn voxel_seats(trace: &Trace, compiled: &CompiledModel, feeds: &Feeds) -> Vec<(u32, u64)> {
    let classes = lane_classes(trace, compiled, &[]).classes;
    (voxel_inputs(trace).iter())
        .filter_map(|input| {
            let rows = (feeds.inputs.iter())
                .filter(|(seat, _)| seat.id == input.id)
                .flat_map(|(_, readers)| readers.iter())
                .filter_map(|class| classes.get(class)?.voxel_rows)
                .min()?;
            Some((input.id, rows))
        })
        .collect()
}

/// States in `inputs` what `seats`, each a voxel input's id and the rows a
/// load serves of it, holds of each: where a fire carries fewer rows than a
/// lane of the program's most reads, the most a lane has here, so a guest
/// reads it and a larger clip is refused by the input's name. An input of no
/// bound is told its seat. What was stated anew, a line each.
pub fn state_seats(inputs: &mut [poem_ir::GuestInput], seats: &[(u32, u64)]) -> Vec<String> {
    use poem_ir::RowCount;
    let mut told = Vec::new();
    for &(id, rows) in seats {
        let Some(input) = inputs.get_mut(id as usize) else {
            continue;
        };
        let lane = u32::try_from(rows).unwrap_or(u32::MAX).max(1);
        let seated = match input.rows {
            Some(RowCount::Most(most)) => RowCount::Most(most.min(lane)),
            // What refuses nothing by its statement serves what is seated.
            Some(RowCount::Sized { of: None, .. } | RowCount::Unbounded) => RowCount::Most(lane),
            // (one run of a clip read in runs: a run a pass, of what is
            // seated)
            Some(RowCount::Sized { most, of }) => RowCount::Sized {
                most: most.min(lane),
                of,
            },
            Some(RowCount::Tiled { most, tile }) => RowCount::Tiled {
                most: most.min(lane),
                tile,
            },
            Some(RowCount::MultipleUpTo {
                multiple,
                most,
                sized,
            }) => RowCount::MultipleUpTo {
                multiple,
                most: if sized { lane } else { most.min(lane) } / multiple.max(1) * multiple,
                sized: false,
            },
            _ => continue,
        };
        if input.rows != Some(seated) {
            told.push(format!(
                "voxel input `{}` is seated at {seated:?}: its program states {:?} a lane",
                input.name, input.rows
            ));
            input.rows = Some(seated);
        }
    }
    told
}

/// The least a lane is served of the `most` voxels of input `id` its program
/// states: a sixteenth, a second or two of sound, or half a minute of one it
/// states longer, or five seconds of its own speech, which its text is cut to;
/// the whole, where every clip is padded to it.
#[must_use]
pub fn least_seat(facts: &poem_ir::Facts, id: u32, most: u32) -> u64 {
    let most = u64::from(most);
    let second = (facts.seconds.iter())
        .find(|&&(at, _)| at == id)
        .map(|&(_, voxels)| u64::from(voxels));
    match second {
        _ if facts.whole_clips => most,
        Some(second) if facts.speaks => most.min(5 * second),
        Some(second) => most.div_ceil(16).min(30 * second),
        None => most.div_ceil(16),
    }
}

/// The part of `scale` of what it states each clip a program is given takes to
/// be served its least ([`least_seat`]). Of a program that speaks, the clips of
/// its sound: the text beside them is short.
#[must_use]
pub fn least_share(facts: &poem_ir::Facts, inputs: &[poem_ir::GuestInput], scale: u64) -> u64 {
    (0u32..)
        .zip(inputs)
        .filter(|(_, input)| input.default.is_none())
        .filter(|&(id, _)| !facts.speaks || facts.seconds.iter().any(|&(at, _)| at == id))
        .filter_map(|(id, input)| {
            let most = clip_most(input).filter(|&most| most > 0)?;
            let least = least_seat(facts, id, most);
            Some((scale * least).div_ceil(u64::from(most)))
        })
        .max()
        .unwrap_or(scale.div_ceil(16))
        .max(1)
}

/// What a refusal says a seat is under ([`least_seat`]).
#[must_use]
pub const fn least_said(facts: &poem_ir::Facts) -> &'static str {
    if facts.whole_clips {
        "the whole, to which every clip is padded"
    } else if facts.speaks {
        "five seconds of speech, and a text is cut no shorter"
    } else {
        "1/16 of it or half a minute of sound, and few clips are shorter"
    }
}

/// The shortest a context a model declares, and no operator states, is cut to
/// for a clip.
pub const LEAST_CONTEXT: u32 = 4096;

/// The longest of a few contexts tried, of whole `page`s and at most `context`
/// tokens, that leaves no clip `short` of its most: `context` where it does, and
/// [`LEAST_CONTEXT`] where none does.
///
/// # Errors
/// Where a context cannot be tried.
pub fn context_beside<E>(
    context: u32,
    page: u32,
    mut short: impl FnMut(u32) -> Result<bool, E>,
) -> Result<u32, E> {
    /// Within a sixteenth of what lies between the two.
    const TRIED: u32 = 4;
    if context <= LEAST_CONTEXT || !short(context)? {
        return Ok(context);
    }
    let (mut whole, mut past) = (LEAST_CONTEXT, context);
    if short(whole)? {
        return Ok(whole);
    }
    for _ in 0..TRIED {
        let mid = u32::midpoint(whole, past) / page.max(1) * page.max(1);
        if mid <= whole {
            break;
        }
        if short(mid)? {
            past = mid;
        } else {
            whole = mid;
        }
    }
    Ok(whole)
}

/// The most of a clip a voxel input states a lane takes, where one pass of it
/// reads the clip whole.
#[must_use]
pub const fn clip_most(input: &poem_ir::GuestInput) -> Option<u32> {
    match input.rows {
        Some(poem_ir::RowCount::Most(n) | poem_ir::RowCount::Sized { most: n, of: None }) => {
            Some(n)
        }
        _ => None,
    }
}

/// `voxels` of input `id` as a user counts them: seconds of a sound
/// ([`poem_ir::Facts::seconds`]), pixels of a picture, else voxels.
#[must_use]
pub fn clip_said(
    facts: &poem_ir::Facts,
    inputs: &[poem_ir::GuestInput],
    id: u32,
    voxels: u64,
) -> String {
    if let Some(&(_, second)) = facts.seconds.iter().find(|&&(at, _)| at == id) {
        let tenths = voxels.saturating_mul(10) / u64::from(second.max(1));
        return format!("{}.{} s of sound", tenths / 10, tenths % 10);
    }
    match inputs.get(id as usize) {
        Some(input) if input.name == "pixels" => format!("{voxels} pixels"),
        _ => format!("{voxels} voxels"),
    }
}

/// What one lane of a program that is given its clips holds of the state pool in
/// a pass as long as its load seats: what its guest binds of the clip and takes
/// back of it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GuestPass {
    /// The bytes of each value it binds, a voxel input's.
    pub read: Vec<u64>,
    /// The bytes of each it takes, a voxel output's.
    pub made: Vec<u64>,
    /// The rows of them all it takes.
    pub rows: u64,
}

impl GuestPass {
    /// The chunks of `chunk` bytes it holds past the one of each guest shape a
    /// pool keeps anyway: every ring it binds of two cells and the one each
    /// answer leaves by, a value of every answer in scratch, and `row_bytes` a
    /// row taken of its tables. A part of over half a chunk lies in its own.
    #[must_use]
    pub fn chunks(&self, chunk: u64, row_bytes: u64) -> u64 {
        let chunk = chunk.max(1);
        let laid = |parts: &[u64]| -> u64 {
            let (large, small): (Vec<u64>, Vec<u64>) =
                parts.iter().partition(|&&part| part > chunk / 2);
            let small = small.iter().sum::<u64>().div_ceil(chunk).saturating_sub(1);
            large.iter().map(|part| part.div_ceil(chunk)).sum::<u64>() + small
        };
        let rings: Vec<u64> = (self.read.iter().map(|&read| read.saturating_mul(2)))
            .chain(self.made.iter().copied())
            .collect();
        laid(&rings) + laid(&[self.made.iter().sum(), self.rows * row_bytes])
    }

    /// The most adjacent chunks one of its parts lies in.
    #[must_use]
    pub fn run(&self, chunk: u64, row_bytes: u64) -> u64 {
        let rings = (self.read.iter().map(|&read| read.saturating_mul(2)))
            .chain([self.made.iter().sum(), self.rows * row_bytes]);
        rings.max().unwrap_or(0).div_ceil(chunk.max(1))
    }
}

/// The [`GuestPass`] of each class `compiled` seats a clip its program is given,
/// at the longest a lane of it reads there. None of a program that draws: its
/// default request states its own ([`poem_ir::Decode`]).
///
/// # Errors
/// Where an output's width cannot be told.
pub fn guest_passes(
    trace: &Trace,
    compiled: &CompiledModel,
    context: u32,
    page_size: u32,
) -> Result<Vec<GuestPass>, String> {
    // (a guest's values are of 4 bytes)
    const VALUE: u64 = 4;
    if trace.facts.draws {
        return Ok(Vec::new());
    }
    let feeds = Feeds::of(trace, compiled);
    let outputs = class_outputs(trace, compiled, context, page_size)?;
    let classes = lane_classes(trace, compiled, &[]).classes;
    let passes = classes.iter().enumerate().filter_map(|(class, lane)| {
        let seated = lane.voxel_rows?;
        let reads: Vec<_> = (feeds.inputs.iter())
            .filter(|(seat, readers)| seat.axis == InputAxis::Voxel && readers.contains(class))
            .map(|(seat, _)| seat)
            .collect();
        let most = (reads.iter())
            .filter_map(|seat| clip_most(trace.inputs.get(seat.id as usize)?))
            .min()?;
        let voxels = seated.min(u64::from(most));
        let mut pass = GuestPass {
            read: (reads.iter())
                .map(|seat| voxels * u64::from(seat.width) * VALUE)
                .collect(),
            ..GuestPass::default()
        };
        for output in outputs
            .iter()
            .filter(|output| output.classes.contains(class))
        {
            let value = output.values.first()?;
            let Ty::Tensor { shape, .. } = &trace.values[value.0 as usize].ty else {
                continue;
            };
            let Some((n, d)) = shape.first().and_then(|dim| dim.voxel_scale()) else {
                continue;
            };
            let rows = (voxels * u64::from(n)).div_ceil(u64::from(d.max(1)));
            pass.made.push(rows * u64::from(output.decl.width) * VALUE);
            pass.rows += rows;
        }
        Some(pass)
    });
    Ok(passes.collect())
}

/// The inputs of clips a program is given that `seats` ([`voxel_seats`], before
/// [`state_seats`] states them) hold less of than the most they state: each
/// one's id, that most and its seat. None of a program that draws, or that
/// states a default size: a smaller picture is still one.
#[must_use]
pub fn short_clips(
    facts: &poem_ir::Facts,
    inputs: &[poem_ir::GuestInput],
    seats: &[(u32, u64)],
) -> Vec<(u32, u32, u64)> {
    (seats.iter())
        .filter(|_| !facts.draws)
        .filter_map(|&(id, seat)| {
            let input = inputs.get(id as usize)?;
            let most = clip_most(input).filter(|_| input.default.is_none())?;
            (seat < u64::from(most)).then_some((id, most, seat))
        })
        .collect()
}

/// Why a load that serves `seats` is refused: one of its [`short_clips`] is
/// under its [`least_seat`], and it would start and refuse every clip.
#[must_use]
pub fn refuses_clips(
    facts: &poem_ir::Facts,
    inputs: &[poem_ir::GuestInput],
    seats: &[(u32, u64)],
) -> Option<String> {
    let short: Vec<String> = (short_clips(facts, inputs, seats).iter())
        .filter(|&&(id, most, seat)| seat < least_seat(facts, id, most))
        .map(|&(id, most, seat)| {
            format!(
                "`{}` {} a lane of the {} its program states",
                inputs[id as usize].name,
                clip_said(facts, inputs, id, seat),
                clip_said(facts, inputs, id, u64::from(most)),
            )
        })
        .collect();
    let least = least_said(facts);
    (!short.is_empty()).then(|| {
        format!(
            "this load would seat {}, under {least}; raise `[engine.memory] budget_device`, or \
             serve a smaller size of the model or a quantized one",
            short.join(", ")
        )
    })
}

/// A voxel input whose exact count of rows a lane, or whose tile, is past what
/// a fire of a class reading it carries ([`exact_past`], [`tiles_past`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactPast {
    pub class: usize,
    pub input: String,
    /// The voxel rows a lane of the class always brings.
    pub needs: u64,
    /// The voxel rows a fire of the class carries.
    pub holds: u64,
}

/// Whether a request can be served from its tokens alone: a class reads
/// them, no voxels and no guest input of rows, and writes an output itself
/// (a text side beside a picture's tower). A class that only feeds another
/// one's rows writes none.
#[must_use]
pub fn serves_text(trace: &Trace, compiled: &CompiledModel) -> bool {
    let fed: Vec<ClassSet> = (Feeds::of(trace, compiled).inputs.into_iter())
        .filter(|(seat, _)| !seat.per_lane())
        .map(|(_, readers)| readers)
        .collect();
    let writes: Vec<ClassSet> = (trace.outputs.iter())
        .map(|output| computing_classes(trace, compiled, output.value))
        .collect();
    (lane_classes(trace, compiled, &[])
        .classes
        .iter()
        .enumerate())
    .any(|(at, class)| {
        class.embeds
            && class.voxel_rows.is_none()
            && !fed.iter().any(|readers| readers.contains(at))
            && writes.iter().any(|classes| classes.contains(at))
    })
}

/// Each class whose fires carry fewer voxel rows than one lane of it
/// always brings: an input it reads states an exact count (patches, each its
/// grid's volume of voxels, where it reads a token grid), so no request of
/// the class can ever fit. A `most` is no such count: a smaller clip fits.
#[must_use]
pub fn exact_past(trace: &Trace, compiled: &CompiledModel) -> Vec<ExactPast> {
    past(trace, compiled, |rows| match rows {
        poem_ir::RowCount::Exact(n)
        | poem_ir::RowCount::PatchesPlus {
            patches: Some(n), ..
        } => Some(n),
        _ => None,
    })
}

/// Each class whose fires carry fewer voxel rows than one tile of an input it
/// reads in tiles: a clip past those rows is cut to tiles no fire holds, and
/// only one within them is read.
#[must_use]
pub fn tiles_past(trace: &Trace, compiled: &CompiledModel) -> Vec<ExactPast> {
    past(trace, compiled, |rows| match rows {
        poem_ir::RowCount::Tiled { tile, .. } => Some(tile),
        _ => None,
    })
}

/// Each class carrying fewer rows a fire than `least` of an input it reads.
fn past(
    trace: &Trace,
    compiled: &CompiledModel,
    least: impl Fn(poem_ir::RowCount) -> Option<u32>,
) -> Vec<ExactPast> {
    let classes = lane_classes(trace, compiled, &[]).classes;
    (voxel_needs(trace, compiled).into_iter())
        .filter_map(|need| {
            let class = classes.get(need.class)?;
            let holds = class.voxel_rows?;
            let volume = class
                .patch
                .map_or(1, |p| p.iter().map(|&n| u64::from(n)).product());
            (need.read.iter())
                .filter_map(|&id| {
                    let input = trace.inputs.get(id as usize)?;
                    let rows = u64::from(least(input.rows?)?) * volume;
                    Some((input.name.clone(), rows))
                })
                .find(|&(_, needs)| needs > holds)
                .map(|(input, needs)| ExactPast {
                    class: need.class,
                    input,
                    needs,
                    holds,
                })
        })
        .collect()
}

/// A host payload of `voxels` voxels for the voxel input `id`, laid at that
/// input's element, with the input.
///
/// # Errors
///
/// `id` names no voxel input of `inputs`, or the payload is not one row of
/// it per voxel.
pub fn voxel_payload(
    inputs: &[Seat],
    id: u32,
    payload: &[f32],
    voxels: u64,
) -> Result<(Seat, Vec<u8>), String> {
    let seat = (inputs.iter())
        .find(|seat| seat.id == id)
        .copied()
        .ok_or_else(|| format!("a voxel payload for guest input {id}, which no voxel input is"))?;
    if payload.len() as u64 != voxels * u64::from(seat.width) {
        return Err(format!(
            "{} values for {voxels} voxels of guest input {id}, {} wide: not one row a voxel",
            payload.len(),
            seat.width
        ));
    }
    Ok((
        seat,
        voxel_bytes(payload, seat.dtype).map_err(str::to_string)?,
    ))
}

/// A voxel payload's values laid at their input's element.
pub fn voxel_bytes(payload: &[f32], element: Dtype) -> Result<Vec<u8>, &'static str> {
    match element {
        Dtype::Bf16 => Ok(payload
            .iter()
            .flat_map(|&v| {
                let bits = v.to_bits();
                (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
            })
            .collect()),
        Dtype::F32 => Ok(payload.iter().flat_map(|&v| v.to_le_bytes()).collect()),
        Dtype::I32 => Ok(payload
            .iter()
            .flat_map(|&v| (v.round() as i32).to_le_bytes())
            .collect()),
        _ => Err("a voxel payload whose input's element is none of `bf16`, `f32` and `i32`"),
    }
}

/// What a lane of a voxel class carries in a fire at most, as its program
/// states it: the voxels it reads, in its own input's voxels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoxelNeed {
    /// `n / d` voxels in for each of the fire's tokens: its tokens are
    /// patches of its voxels (`n / d` voxels a patch), or it reads, or
    /// makes, what such a class reads.
    PerToken(u32, u32),
    /// At most this many voxels in a lane: its voxel input states them
    /// (`rows = n`, `rows = most(n)`), or it reads, or makes, what such a
    /// class reads; a fire is seated for as many lanes as share it
    /// ([`lanes_seated`]). With `of`, the most is one run of a
    /// clip of `of` voxels read a run a fire: a share `k` of the lane seats `min(n, of × k)`.
    PerLane(u64, Option<u64>),
    /// At most `most` voxels in a lane, read in fires of at least `tile`
    /// where a deployment seats less than the whole, or it reads, or makes, what such a class
    /// reads.
    Tiled { most: u64, tile: u64 },
}

/// The lanes one fire of a voxel class is seated for: as many of the
/// `lanes` a load seats as its room lets (`fits`, no more lanes fitting than
/// the fewest that do not), never less than the one its program states the
/// need of ([`VoxelNeed::PerLane`]). A program says what a lane reads; how
/// many share a fire is the load's to find.
#[must_use]
pub fn lanes_seated(lanes: u32, fits: impl Fn(u32) -> bool) -> u32 {
    let (mut held, mut past) = (1, lanes.max(1).saturating_add(1));
    while past - held > 1 {
        let between = held + (past - held) / 2;
        if fits(between) {
            held = between;
        } else {
            past = between;
        }
    }
    held
}

/// A voxel class's need ([`VoxelNeed`]), `None` where nothing its program
/// states gives one; `input` the voxel input it reads (or the patches it
/// attends), by name, for a refusal to name it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassNeed {
    pub class: usize,
    pub input: String,
    /// The voxel inputs it reads, by id (an input as stated: another
    /// reading's of the same name stated otherwise is another).
    pub read: Vec<u32>,
    pub need: Option<VoxelNeed>,
}

fn reduced(n: u64, d: u64) -> (u32, u32) {
    let (mut a, mut b) = (n, d);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let g = a.max(1);
    (
        u32::try_from(n / g).unwrap_or(u32::MAX),
        u32::try_from(d / g).unwrap_or(u32::MAX),
    )
}

impl VoxelNeed {
    /// This need over a scale of `n / d` (a value of a class at `n / d` of
    /// its input's voxels is another's input): what the class reads for
    /// the other to read this.
    #[must_use]
    pub fn under(self, (n, d): (u32, u32)) -> VoxelNeed {
        match self {
            VoxelNeed::PerToken(a, b) => {
                let (a, b) = reduced(
                    u64::from(a) * u64::from(d.max(1)),
                    u64::from(b) * u64::from(n.max(1)),
                );
                VoxelNeed::PerToken(a, b)
            }
            VoxelNeed::PerLane(rows, of) => {
                let at = |v: u64| (v * u64::from(d.max(1))).div_ceil(u64::from(n.max(1)));
                VoxelNeed::PerLane(at(rows), of.map(at))
            }
            VoxelNeed::Tiled { most, tile } => {
                let at = |v: u64| (v * u64::from(d.max(1))).div_ceil(u64::from(n.max(1)));
                VoxelNeed::Tiled {
                    most: at(most),
                    tile: at(tile),
                }
            }
        }
    }

    /// The voxels in a fire of `tokens` tokens and `clips` lanes needs.
    #[must_use]
    pub fn voxels(self, tokens: u32, clips: u32) -> u64 {
        match self {
            VoxelNeed::PerToken(n, d) => {
                (u64::from(tokens) * u64::from(n)).div_ceil(u64::from(d.max(1)))
            }
            VoxelNeed::PerLane(rows, _) | VoxelNeed::Tiled { most: rows, .. } => {
                rows * u64::from(clips.max(1))
            }
        }
    }
}

/// The readings a class of the words `words` is of, each by the bits of its
/// value of the switch `reading`: a pass is of one reading, so no request has
/// lanes of two classes of none in common in one fire. One for a program of
/// none.
#[must_use]
pub fn readings_of(facts: &poem_ir::Facts, words: &[u64]) -> Vec<u64> {
    let bits = (facts.table.iter().enumerate())
        .filter(|(_, fact)| matches!(fact, poem_ir::Fact::Switch { name, .. } if name == "reading"))
        .fold(0u64, |bits, (bit, _)| bits | 1 << bit);
    let mut readings: Vec<u64> = words.iter().map(|word| word & bits).collect();
    readings.sort_unstable();
    readings.dedup();
    readings
}

/// Each voxel class's need, as its program states it: a class attending
/// patches of its voxels needs the fire's tokens' patches; a class whose
/// voxel input states its rows (`rows = n`, `rows = most(n)`) those. A class
/// of neither reads what another reads (the same input) or makes it (an
/// output of the name and width of the other's input, at its own scale), and
/// takes that one's need; or token rows make it, a lane's all in one fire, and
/// it needs a voxel for each of the fire's tokens. In class order.
#[must_use]
pub fn voxel_needs(trace: &Trace, compiled: &CompiledModel) -> Vec<ClassNeed> {
    let classes = compiled.classes.classes.len();
    // Each voxel input: its name, width, stated rows, id (the input
    // as stated: a reading stating it otherwise reads another of the same
    // name) and readers.
    let mut inputs: Vec<VoxelInput> = Vec::new();
    let mut patched: Vec<(u32, ClassSet)> = Vec::new();
    for (at, decl) in trace.values.iter().enumerate() {
        match decl.def {
            Def::Input(RuntimeInput::Guest {
                id,
                axis: InputAxis::Voxel,
                width,
                ..
            }) => {
                let Some(named) = trace.inputs.get(id as usize) else {
                    continue;
                };
                let readers = reader_classes(trace, compiled, ValueId(at as u32));
                inputs.push((named.name.clone(), width, named.rows, id, readers));
            }
            Def::Input(RuntimeInput::TokenGrid { p }) => {
                let readers = reader_classes(trace, compiled, ValueId(at as u32));
                patched.push((p.iter().product(), readers));
            }
            _ => {}
        }
    }
    // Each voxel output: its name, width, scale over its class's input,
    // and the classes making it.
    let made: Vec<VoxelMade> = trace
        .outputs
        .iter()
        .filter_map(|output| {
            let decl = trace.values.get(output.value.0 as usize)?;
            let Ty::Tensor { shape, .. } = &decl.ty else {
                return None;
            };
            let scale = shape.first()?.voxel_scale()?;
            let width = decl.ty.row_shape().map(|(_, width)| width)?;
            Some((
                output.name.clone(),
                u32::try_from(width).ok()?,
                scale,
                computing_classes(trace, compiled, output.value),
            ))
        })
        .collect();
    let mut needs: Vec<Option<ClassNeed>> = vec![None; classes];
    for (class, slot) in needs.iter_mut().enumerate() {
        let reading: Vec<_> = (inputs.iter())
            .filter(|(.., readers)| readers.contains(class))
            .collect();
        let patches = patched.iter().find(|(_, readers)| readers.contains(class));
        if reading.is_empty() && patches.is_none() {
            continue;
        }
        let input = reading
            .first()
            .map_or_else(|| "patches".to_string(), |(name, ..)| name.clone());
        let read_ids: Vec<u32> = reading.iter().map(|(_, _, _, id, _)| *id).collect();
        // An exact count is the rows the clip's tokens are: its patches,
        // each its grid's volume of voxels, where it reads a token grid.
        let volume = patches.map_or(1, |(volume, _)| u64::from(*volume));
        // Each input's voxels a lane, and the least of them a fire reads
        // (a tile's, else all of them).
        let stated_of = |(_, _, rows, ..): &&VoxelInput| {
            match rows {
                Some(poem_ir::RowCount::Exact(n)) => {
                    let n = u64::from(*n) * volume;
                    Some((n, n, false, None))
                }
                // (a class attending its patches is read a token at a time,
                // whatever most its input states: that bounds a lane's
                // tokens)
                Some(
                    poem_ir::RowCount::Most(_)
                    | poem_ir::RowCount::Sized { .. }
                    | poem_ir::RowCount::MultipleUpTo { .. },
                ) if patches.is_some() => None,
                Some(
                    poem_ir::RowCount::Most(n)
                    | poem_ir::RowCount::Sized { most: n, of: None }
                    | poem_ir::RowCount::MultipleUpTo { most: n, .. },
                ) => {
                    let n = u64::from(*n);
                    Some((n, n, false, None))
                }
                // (one run of a clip read in runs: a share of the clip, up
                // to the run)
                Some(poem_ir::RowCount::Sized {
                    most: n,
                    of: Some(of),
                }) => {
                    let n = u64::from(*n);
                    Some((n, n, false, Some(u64::from(*of))))
                }
                Some(poem_ir::RowCount::Tiled { most, tile }) => {
                    Some((u64::from(*most), u64::from(*tile), true, None))
                }
                _ => None,
            }
        };
        // A lane's inputs lie over the same clips: the class needs the most
        // any of them reads, counted once; one stating none leaves the class
        // none stated.
        type Stated = (u64, u64, bool, Option<u64>);
        let stated = (reading.iter().map(stated_of))
            .try_fold(None, |held: Option<Stated>, one| {
                let (most, least, tiled, of) = one?;
                Some(Some(held.map_or(
                    (most, least, tiled, of),
                    |(m, l, t, o)| {
                        let of = match (o, of) {
                            (None, None) => None,
                            (o, of) => Some(o.unwrap_or(m).max(of.unwrap_or(most))),
                        };
                        (m.max(most), l.max(least), t || tiled, of)
                    },
                )))
            })
            .flatten()
            .map(|(most, least, tiled, of)| {
                if tiled {
                    // (a run beside a tiled input is seated whole, its clip's
                    // share not read: no program states the two together)
                    VoxelNeed::Tiled { most, tile: least }
                } else {
                    VoxelNeed::PerLane(most, of)
                }
            });
        let need = stated.or_else(|| patches.map(|(volume, _)| VoxelNeed::PerToken(*volume, 1)));
        *slot = Some(ClassNeed {
            class,
            input,
            read: read_ids,
            need,
        });
    }
    // A class of no need of its own takes the need of a class reading what
    // it reads, or what it makes.
    let derived = |needs: &mut [Option<ClassNeed>]| {
        derive(
            needs,
            &inputs,
            &made,
            |n| n.need,
            VoxelNeed::under,
            |n| n.need.is_none(),
            |n, need| n.need = Some(need),
        );
    };
    derived(&mut needs);
    // One left reads what token rows make, whose lane no guest cuts: as many
    // as one fire's tokens.
    let readings = trace.readings(&compiled.classes);
    let whole = |class: usize| {
        let reading = readings.get(class).copied().flatten();
        reading.is_some_and(|reading| reading.whole != poem_ir::Whole::Cut)
    };
    let by_tokens = |(name, width, ..): &VoxelInput| {
        trace.outputs.iter().any(|output| {
            let row =
                (trace.values.get(output.value.0 as usize)).and_then(|decl| decl.ty.row_shape());
            output.name == *name
                && row.is_some_and(|(rows, wide)| {
                    wide == u64::from(*width) && matches!(rows, Dim::Tokens | Dim::Readouts)
                })
                && (computing_classes(trace, compiled, output.value).iter()).all(whole)
        })
    };
    for (class, slot) in needs.iter_mut().enumerate() {
        let mut read = inputs.iter().filter(|(.., by)| by.contains(class));
        if let Some(need) = slot.as_mut().filter(|need| need.need.is_none())
            && let (Some(input), None) = (read.next(), read.next())
            && by_tokens(input)
        {
            need.need = Some(VoxelNeed::PerToken(1, 1));
        }
    }
    derived(&mut needs);
    needs.into_iter().flatten().collect()
}

/// A voxel input of a program: its name, width, stated rows, its id (the input as stated: a reading stating it
/// otherwise reads another of the same name) and the classes reading it.
type VoxelInput = (String, u32, Option<poem_ir::RowCount>, u32, ClassSet);

/// A voxel output: its name, width, scale over its class's input and the
/// classes making it.
type VoxelMade = (String, u32, (u32, u32), ClassSet);

/// Each class `open` holds of nothing its own gives (`get`) takes it of a
/// class reading what it reads, of one reading what it makes (over the
/// output's scale, `under`), or of one making what it reads; until none
/// changes.
fn derive<T: Copy>(
    needs: &mut [Option<ClassNeed>],
    inputs: &[VoxelInput],
    made: &[VoxelMade],
    get: impl Fn(&ClassNeed) -> Option<T>,
    under: impl Fn(T, (u32, u32)) -> T,
    open: impl Fn(&ClassNeed) -> bool,
    set: impl Fn(&mut ClassNeed, T),
) {
    loop {
        let mut changed = false;
        for class in 0..needs.len() {
            if !needs[class].as_ref().is_some_and(&open) {
                continue;
            }
            // (the need of a class reading the input stated so: by its id,
            // not its name, which another reading may state otherwise)
            let need_of = |read: &dyn Fn(&str, u32, u32) -> bool| {
                inputs
                    .iter()
                    .filter(|(n, w, _, id, _)| read(n, *w, *id))
                    .flat_map(|(.., readers)| readers.iter())
                    .find_map(|other| needs[other].as_ref().and_then(&get))
            };
            let shared = inputs
                .iter()
                .filter(|(.., readers)| readers.contains(class))
                .find_map(|(_, _, _, id, _)| need_of(&|_, _, other| other == *id));
            let fed = || {
                made.iter()
                    .filter(|(.., makers)| makers.contains(class))
                    .find_map(|(name, width, scale, _)| {
                        need_of(&|n, w, _| n == name && w == *width).map(|need| under(need, *scale))
                    })
            };
            // (it reads what another makes, at that one's scale over its own
            // input: the other's need over it)
            let reads_made = || {
                inputs
                    .iter()
                    .filter(|(.., readers)| readers.contains(class))
                    .find_map(|(name, width, ..)| {
                        made.iter()
                            .filter(|(n, w, ..)| n == name && w == width)
                            .find_map(|(_, _, (n, d), makers)| {
                                makers.iter().find_map(|other| {
                                    let need = get(needs[other].as_ref()?)?;
                                    Some(under(need, (*d, *n)))
                                })
                            })
                    })
            };
            if let Some(need) = shared.or_else(fed).or_else(reads_made) {
                if let Some(slot) = needs[class].as_mut() {
                    set(slot, need);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Why a clip of `extent` a lane of `class` lays is refused by a conv of
/// `trace` reflecting its pads: a side of the clip that conv reads (the box
/// the grid rules making its grid from the fire's map the clip to) reflected
/// as wide as its axis has no voxels to mirror ([`poem_ir::PadMode::refusal`]).
/// None where every reflecting conv the class runs mirrors its clip.
#[must_use]
pub fn reflect_refusal(
    trace: &Trace,
    classes: &poem_ir::ClassTable,
    class: usize,
    extent: [u32; 3],
) -> Option<String> {
    reflect_short(trace, classes, class, extent).map(|(_, why)| why)
}

/// The least clip of whole `steps` (a plan's token patch) that every conv
/// reflecting its pads over `class`'s lanes mirrors where it reads it
/// ([`reflect_refusal`]): a step longer on each axis read too short.
#[must_use]
pub fn reflect_least(
    trace: &Trace,
    classes: &poem_ir::ClassTable,
    class: usize,
    steps: [u32; 3],
) -> [u32; 3] {
    let steps = steps.map(|step| step.max(1));
    let mut extent = steps;
    // Each rule is monotone along each axis, so a conv's read too short
    // grows with its clip; the bound only stops a rule that never grows.
    for _ in 0..1 << 12 {
        let Some((axis, _)) = reflect_short(trace, classes, class, extent) else {
            break;
        };
        extent[axis] += steps[axis];
    }
    extent
}

/// The least clip a load names `class`'s kernels by: one every conv of it
/// mirrors ([`reflect_least`]) and every grid of it holds a voxel of, its
/// planes grown, a token patch at a time where token rows are its
/// clip's, until the bounds of every tiling the class runs (`conv.windows`)
/// hold a window, so an attention over them is named: a tower that halves
/// its grid past its patch leaves less than a cell of one. Where no token
/// rows are its clip's (`patch` none) it has rows past its first to bind a
/// run from too.
///
/// A class that reads a picture of one stated grid is named by that one: no
/// fire brings it another, and its program states the rows its windows pad
/// to for no other.
///
/// # Errors
///
/// The last clip looked at, where none so far is one.
pub fn naming_clip(
    trace: &Trace,
    classes: &poem_ir::ClassTable,
    class: usize,
    patch: Option<[u32; 3]>,
) -> Result<[u32; 3], [u32; 3]> {
    if let Some([h, w]) = stated_grid(trace, classes, class) {
        return Ok([1, h, w]);
    }
    let mut extent = least_named(trace, classes, class, patch)?;
    // Each extent a whole number of its token patch and of every grid the
    // class reads group bounds at (`GeomKind::GroupIndptrAt`'s `down`), so
    // of their least common multiple: a clip they do not divide is a fire's
    // to refuse ([`Feeds::check_clips`]), never the load's to lay.
    // (the grids aren't asked again: no program folds by what its group
    // grids don't divide by)
    let downs = group_downs(trace, classes, class);
    for axis in 0..3 {
        let whole = (downs.iter().map(|down| down[axis]))
            .chain(patch.map(|patch| patch[axis]))
            .fold(1, |whole, side| lcm(whole, side.max(1)));
        extent[axis] = extent[axis].next_multiple_of(whole);
    }
    Ok(extent)
}

/// The one grid an input `class` reads states for its pictures.
fn stated_grid(trace: &Trace, classes: &poem_ir::ClassTable, class: usize) -> Option<[u32; 2]> {
    (trace.nodes.iter())
        .filter(|node| runs(classes, class, node))
        .find_map(|node| {
            let mut read = Vec::new();
            node.op.inputs(&mut read);
            read.into_iter()
                .find_map(|value| match trace.values.get(value.0 as usize)?.def {
                    Def::Input(RuntimeInput::Guest { id, .. }) => {
                        trace.inputs.get(id as usize)?.grid
                    }
                    _ => None,
                })
        })
}

fn lcm(a: u32, b: u32) -> u32 {
    let gcd = |mut a: u32, mut b: u32| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    a / gcd(a, b).max(1) * b
}

/// The grids a lane of `class` reads group bounds at, each extent divided by
/// its `down`.
#[must_use]
pub fn group_downs(trace: &Trace, classes: &poem_ir::ClassTable, class: usize) -> Vec<[u32; 3]> {
    let mut downs = Vec::new();
    for node in trace.nodes.iter().filter(|node| runs(classes, class, node)) {
        let mut read = Vec::new();
        node.op.inputs(&mut read);
        for value in read {
            if let Some(Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptrAt { down, .. },
            })) = trace.values.get(value.0 as usize).map(|decl| &decl.def)
                && !downs.contains(down)
            {
                downs.push(*down);
            }
        }
    }
    downs
}

/// [`naming_clip`]'s clip before it is held to the class's group grids.
fn least_named(
    trace: &Trace,
    classes: &poem_ir::ClassTable,
    class: usize,
    patch: Option<[u32; 3]>,
) -> Result<[u32; 3], [u32; 3]> {
    let steps = patch.unwrap_or([1, 1, 1]).map(|step| step.max(1));
    let mut extent = steps;
    // Every grid the class makes of its clip holds a voxel: what is averaged
    // or folded down over a clip less than a cell of it leaves a kernel no
    // row to be named by. Each rule takes an axis by itself.
    let made: Vec<Vec<poem_ir::GridRule>> = (trace.nodes.iter())
        .filter(|node| runs(classes, class, node))
        .filter_map(|node| match &node.op {
            poem_ir::Operation::Conv(poem_ir::Conv::Grid { y, .. }) => grid_rules(trace, *y),
            _ => None,
        })
        .collect();
    let emptied = |extent: [u32; 3]| {
        (0..3).find(|&axis| {
            made.iter().any(|rules| {
                (rules.iter())
                    .try_fold(extent[axis], |n, rule| rule.out_along(axis, n))
                    .is_none_or(|n| n == 0)
            })
        })
    };
    let bounds: Vec<(u32, u32)> = (trace.nodes.iter())
        .filter(|node| runs(classes, class, node))
        .filter_map(|node| match &node.op {
            poem_ir::Operation::Conv(poem_ir::Conv::Windows { indptr, .. }) => {
                match &trace.values.get(indptr.0 as usize)?.ty {
                    poem_ir::Ty::Tensor { shape, .. } => match shape.first() {
                        Some(&poem_ir::Dim::VoxelsScaled(num, den)) => Some((num, den)),
                        _ => None,
                    },
                    poem_ir::Ty::Struct(_) => None,
                }
            }
            _ => None,
        })
        .collect();
    // A side grown for one need may leave another no whole cell (3 is no
    // whole number of a fold by 2), so each growth asks them all again.
    for _ in 0..1 << 12 {
        let short = || reflect_short(trace, classes, class, extent).map(|(axis, _)| axis);
        if let Some(axis) = emptied(extent).or_else(short) {
            extent[axis] += steps[axis];
            continue;
        }
        let rows = extent.iter().product::<u32>();
        if (patch.is_some() || rows > 2)
            && (bounds.iter())
                .all(|&(num, den)| poem_ir::value::scaled_span(num, den, 0, rows).1 >= 2)
        {
            return Ok(extent);
        }
        for axis in [1, 2] {
            extent[axis] += steps[axis];
        }
    }
    Err(extent)
}

/// The rules making `grid` from the fire's own, in turn; none where another
/// op made it.
fn grid_rules(trace: &Trace, grid: ValueId) -> Option<Vec<poem_ir::GridRule>> {
    use poem_ir::{Conv, Operation};
    let mut rules = Vec::new();
    let mut at = grid;
    while !matches!(
        trace.values.get(at.0 as usize)?.def,
        Def::Input(RuntimeInput::Grid)
    ) {
        let (from, rule) = trace.nodes.iter().find_map(|node| match &node.op {
            Operation::Conv(Conv::Grid { grid, rule, y }) if *y == at => Some((*grid, *rule)),
            _ => None,
        })?;
        rules.push(rule);
        at = from;
        if rules.len() > trace.values.len() {
            return None;
        }
    }
    rules.reverse();
    Some(rules)
}

/// Whether a lane of `class` runs `node`.
fn runs(classes: &poem_ir::ClassTable, class: usize, node: &poem_ir::Node) -> bool {
    classes
        .classes
        .get(class)
        .is_none_or(|class| class.words.iter().any(|&word| node.guard.holds(word)))
}

/// [`reflect_refusal`], with the clip's axis too short.
fn reflect_short(
    trace: &Trace,
    classes: &poem_ir::ClassTable,
    class: usize,
    extent: [u32; 3],
) -> Option<(usize, String)> {
    use poem_ir::{Conv, Operation, PadMode};

    // None where another op made the grid or a rule maps the clip to nothing.
    let boxed = |grid: ValueId| -> Option<[u32; 3]> {
        (grid_rules(trace, grid)?.into_iter()).try_fold(extent, |e, rule| rule.out_extent(e))
    };
    trace.nodes.iter().find_map(|node| {
        let Operation::Conv(Conv::Conv3d {
            grid,
            pad,
            pad_back,
            causal_t,
            pad_mode,
            ..
        }) = &node.op
        else {
            return None;
        };
        // (its guard asked last: a fire asks this of every clip, and few
        // nodes are such a conv)
        if !pad_mode.contains(&PadMode::Reflect) || !runs(classes, class, node) {
            return None;
        }
        // A box with no voxels has nothing to read, mirrored or not.
        let read = boxed(*grid).filter(|read| !read.contains(&0))?;
        let why = PadMode::refusal(*pad_mode, *pad, *pad_back, *causal_t, read)?;
        let (axis, _) = PadMode::short(*pad_mode, *pad, *pad_back, *causal_t, read)?;
        let side = |e: [u32; 3]| format!("{}x{}x{}", e[0], e[1], e[2]);
        Some((
            axis,
            if read == extent {
                format!("a {} clip: {why}", side(extent))
            } else {
                format!(
                    "a {} clip, {} where that conv reads it: {why}",
                    side(extent),
                    side(read)
                )
            },
        ))
    })
}
