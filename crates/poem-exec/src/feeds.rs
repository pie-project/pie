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
    let embeds = classes_reading(trace, compiled, |def| {
        matches!(def, Def::Input(RuntimeInput::Tokens))
    });
    let wide = classes_running(trace, compiled, |op| {
        matches!(
            op,
            poem_ir::Operation::Attn(poem_ir::Attn::Paged { causal: false, .. })
        )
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
                whole: {
                    let stated = (trace.whole_tokens.iter())
                        .filter(|whole| landed.words.iter().any(|&word| whole.over.holds(word)));
                    let lanes = stated.clone().map(|whole| whole.lanes).max();
                    // (the longest stated, none where one states no length:
                    // it reads all a lane's rows)
                    let most = stated
                        .map(|whole| whole.most)
                        .try_fold(0, |longest, most| most.map(|most| longest.max(most)));
                    lanes.map(|lanes| poem_ir::WholePass {
                        lanes,
                        // (a position table bounds a lane's rows, and the
                        // length the program states, where it states one)
                        positions: (positions(class).into_iter()).chain(most).min(),
                    })
                },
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
            })
            .collect(),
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

/// A voxel input of an exact count of rows a lane, past what a fire of a
/// class reading it carries ([`exact_past`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactPast {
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

/// The first class whose fires carry fewer voxel rows than one lane of it
/// always brings: an input it reads states an exact count (patches, each its
/// grid's volume of voxels, where it reads a token grid), so no request of
/// the class can ever fit. A `most` is no such count: a smaller clip fits.
#[must_use]
pub fn exact_past(trace: &Trace, compiled: &CompiledModel) -> Option<ExactPast> {
    let classes = lane_classes(trace, compiled, &[]).classes;
    voxel_needs(trace, compiled).into_iter().find_map(|need| {
        let class = classes.get(need.class)?;
        let holds = class.voxel_rows?;
        let volume = class
            .patch
            .map_or(1, |p| p.iter().map(|&n| u64::from(n)).product());
        (need.read.iter())
            .filter_map(|&id| {
                let input = trace.inputs.get(id as usize)?;
                let rows = match input.rows? {
                    poem_ir::RowCount::Exact(n)
                    | poem_ir::RowCount::PatchesPlus {
                        patches: Some(n), ..
                    } => u64::from(n) * volume,
                    _ => return None,
                };
                Some((input.name.clone(), rows))
            })
            .find(|&(_, needs)| needs > holds)
            .map(|(input, needs)| ExactPast {
                input,
                needs,
                holds,
            })
    })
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
    /// (`rows = n`, `rows = most(n)`; that many times over where a pass
    /// that is never cut carries `lanes` lanes of it), or it reads, or
    /// makes, what such a class reads. With `of`, the most is one run of a
    /// clip of `of` voxels read a run a fire (`rows = made_for(n, of =
    /// whole)`): a share `k` of the lane seats `min(n, of × k)`.
    PerLane(u64, Option<u64>),
    /// At most `most` voxels in a lane, read in fires of at least `tile`
    /// where a deployment seats less than the whole (its voxel input states
    /// `rows = most(n, tile = t)`), or it reads, or makes, what such a class
    /// reads.
    Tiled { most: u64, tile: u64 },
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

/// Each voxel class's need, as its program states it: a class attending
/// patches of its voxels needs the fire's tokens' patches; a class whose
/// voxel input states its rows (`rows = n`, `rows = most(n)`) those. A class
/// of neither reads what another reads (the same input) or makes it (an
/// output of the name and width of the other's input, at its own scale), and
/// takes that one's need. In class order.
#[must_use]
pub fn voxel_needs(trace: &Trace, compiled: &CompiledModel) -> Vec<ClassNeed> {
    let classes = compiled.classes.classes.len();
    // Each voxel input: its name, width, stated rows, lanes, id (the input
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
                inputs.push((
                    named.name.clone(),
                    width,
                    named.rows,
                    named.lanes.unwrap_or(1),
                    id,
                    readers,
                ));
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
    // The lanes of an input one pass never cut carries, where it states them.
    let uncut = |id: u32| trace.inputs.get(id as usize).and_then(|input| input.lanes);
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
        let read_ids: Vec<u32> = reading.iter().map(|(_, _, _, _, id, _)| *id).collect();
        // An exact count is the rows the clip's tokens are: its patches,
        // each its grid's volume of voxels, where it reads a token grid.
        let volume = patches.map_or(1, |(volume, _)| u64::from(*volume));
        // Each input's voxels a lane, and the least of them a fire reads
        // (a tile's, else all of them). (a pass that is never cut carries
        // `lanes` lanes of it together: a fire of it reads them all)
        let stated_of = |(_, _, rows, lanes, id, _): &&VoxelInput| {
            let lanes = u64::from(*lanes);
            match rows {
                Some(poem_ir::RowCount::Exact(n)) => {
                    let n = u64::from(*n) * volume * lanes;
                    Some((n, n, false, None))
                }
                // (a class attending its patches, of a pass a fire may cut,
                // is read a token at a time, whatever most its input states:
                // that bounds a lane's tokens; a pass never cut is read whole)
                Some(
                    poem_ir::RowCount::Most(_)
                    | poem_ir::RowCount::Sized { .. }
                    | poem_ir::RowCount::MultipleUpTo { .. },
                ) if patches.is_some() && uncut(*id).is_none() => None,
                Some(
                    poem_ir::RowCount::Most(n)
                    | poem_ir::RowCount::Sized { most: n, of: None }
                    | poem_ir::RowCount::MultipleUpTo { most: n, .. },
                ) => {
                    let n = u64::from(*n) * lanes;
                    Some((n, n, false, None))
                }
                // (one run of a clip read in runs: a share of the clip, up
                // to the run)
                Some(poem_ir::RowCount::Sized {
                    most: n,
                    of: Some(of),
                }) => {
                    let n = u64::from(*n) * lanes;
                    Some((n, n, false, Some(u64::from(*of) * lanes)))
                }
                Some(poem_ir::RowCount::Tiled { most, tile }) => Some((
                    u64::from(*most) * lanes,
                    u64::from(*tile) * lanes,
                    true,
                    None,
                )),
                _ => None,
            }
        };
        // A lane holds a clip of every input its class reads at once (a
        // picture and its references): the class needs them all together,
        // a fire of it each one's whole beside a tile of a tiled one; one
        // stating none leaves the class none stated. (a run of a clip read
        // in runs beside another input: the clip and the other's whole)
        type Stated = (u64, u64, bool, Option<u64>);
        let stated = (reading.iter().map(stated_of))
            .try_fold(None, |held: Option<Stated>, one| {
                let (most, least, tiled, of) = one?;
                Some(Some(held.map_or(
                    (most, least, tiled, of),
                    |(m, l, t, o)| {
                        let of = match (o, of) {
                            (None, None) => None,
                            (o, of) => Some(o.unwrap_or(m) + of.unwrap_or(most)),
                        };
                        (m + most, l + least, t || tiled, of)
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
    derive(
        &mut needs,
        &inputs,
        &made,
        |n| n.need,
        VoxelNeed::under,
        |n| n.need.is_none(),
        |n, need| n.need = Some(need),
    );
    needs.into_iter().flatten().collect()
}

/// A voxel input of a program: its name, width, stated rows, the lanes a
/// pass carries of it, its id (the input as stated: a reading stating it
/// otherwise reads another of the same name) and the classes reading it.
type VoxelInput = (String, u32, Option<poem_ir::RowCount>, u32, u32, ClassSet);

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
                    .filter(|(n, w, _, _, id, _)| read(n, *w, *id))
                    .flat_map(|(.., readers)| readers.iter())
                    .find_map(|other| needs[other].as_ref().and_then(&get))
            };
            let shared = inputs
                .iter()
                .filter(|(.., readers)| readers.contains(class))
                .find_map(|(_, _, _, _, id, _)| need_of(&|_, _, other| other == *id));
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

/// The least clip a load names `class`'s kernels by: [`reflect_least`]'s,
/// its planes grown, a token patch at a time where token rows are its
/// clip's, until the bounds of every tiling the class runs (`conv.windows`)
/// hold a window, so an attention over them is named: a tower that halves
/// its grid past its patch leaves less than a cell of one. Where no token
/// rows are its clip's (`patch` none) it has rows past its first to bind a
/// run from too.
#[must_use]
pub fn naming_clip(
    trace: &Trace,
    classes: &poem_ir::ClassTable,
    class: usize,
    patch: Option<[u32; 3]>,
) -> [u32; 3] {
    let mut extent = least_named(trace, classes, class, patch);
    // Each extent a whole number of its token patch and of every grid the
    // class reads group bounds at (`GeomKind::GroupIndptrAt`'s `down`), so
    // of their least common multiple: a clip they do not divide is a fire's
    // to refuse ([`Feeds::check_clips`]), never the load's to lay.
    let downs = group_downs(trace, classes, class);
    for axis in 0..3 {
        let whole = (downs.iter().map(|down| down[axis]))
            .chain(patch.map(|patch| patch[axis]))
            .fold(1, |whole, side| lcm(whole, side.max(1)));
        extent[axis] = extent[axis].next_multiple_of(whole);
    }
    extent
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
) -> [u32; 3] {
    let steps = patch.unwrap_or([1, 1, 1]).map(|step| step.max(1));
    let mut extent = reflect_least(trace, classes, class, steps);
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
    for _ in 0..1 << 12 {
        let rows = extent.iter().product::<u32>();
        if (patch.is_some() || rows > 2)
            && (bounds.iter())
                .all(|&(num, den)| poem_ir::value::scaled_span(num, den, 0, rows).1 >= 2)
        {
            break;
        }
        for axis in [1, 2] {
            extent[axis] += steps[axis];
        }
    }
    extent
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

    // The box a clip of `extent` is in `grid`: the rules making it from the
    // fire's grid applied in turn; none where another op made it or a rule
    // maps the clip to nothing.
    let boxed = |grid: ValueId| -> Option<[u32; 3]> {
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
        rules
            .iter()
            .rev()
            .try_fold(extent, |e, rule| rule.out_extent(e))
    };
    trace
        .nodes
        .iter()
        .filter(|node| runs(classes, class, node))
        .find_map(|node| {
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
            if !pad_mode.contains(&PadMode::Reflect) {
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
