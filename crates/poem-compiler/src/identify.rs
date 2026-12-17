//! Which model entry reads a checkpoint nothing named one for: told from the
//! names and shapes its headers state and the configuration facts each
//! entry states of itself (`checkpoint(..., states = ...)`), and never by a guess between entries that read it alike.

use std::collections::BTreeSet;

use checkpoint::file::Metadata;
use poem::Platform;
use poem::star::{Fit, Program, Shared};

use crate::catalog::Deployment;

/// Why no one entry was picked for a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unidentified {
    /// No entry finds every weight it needs. The one that came closest and
    /// what it misses, where any reads the checkpoint's format at all.
    None { closest: Option<(String, String)> },
    /// Several read it alike, each by its stem.
    Several { entries: Vec<String> },
}

impl std::fmt::Display for Unidentified {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None { closest: None } => {
                write!(f, "no model entry reads this checkpoint's format")
            }
            Self::None {
                closest: Some((entry, miss)),
            } => write!(
                f,
                "no model entry finds every weight it needs in this checkpoint; `{entry}` came \
                 closest: {miss}"
            ),
            Self::Several { entries } => write!(
                f,
                "several model entries read this checkpoint alike, and nothing it states tells \
                 which it is: {}",
                entries
                    .iter()
                    .map(|e| format!("`{e}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

impl std::error::Error for Unidentified {}

impl Unidentified {
    /// This refusal, and where several entries read the checkpoint, the
    /// `command` that names each, a line apiece, for its host to print.
    #[must_use]
    pub fn naming_each(&self, command: impl Fn(&str) -> String) -> String {
        match self {
            Self::None { .. } => self.to_string(),
            Self::Several { entries } => std::iter::once(format!("{self}; name one:"))
                .chain(entries.iter().map(|entry| format!("  {}", command(entry))))
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

/// An entry that reads the checkpoint whole, and the tensors its weights of
/// no part read.
struct Reading {
    served: Deployment,
    reads: BTreeSet<String>,
}

/// What was identified: the deployment, and the entries left out for reading
/// a piece of what it reads whole, each with the one that does.
pub struct Identified {
    pub served: Deployment,
    pub within: Vec<(String, String)>,
}

/// The one of `programs` (each under its entry's stem) that reads `source`
/// (a checkpoint, no artifact, described by `metadata`), serving it as it is
/// stored.
///
/// Every entry is first asked whether it fits, which its first tensor of
/// another shape answers, and only those that may are tried whole.
///
/// An entry reads a checkpoint that holds every weight it needs at the shape
/// it states. One whose weights of no part read strictly fewer of its tensors
/// than another's do (a miniature: the first layers of the model it is cut
/// from) is left out: it reads a piece of what the other reads whole. One
/// merely stating no part the checkpoint holds (a tower, a draft head) is
/// not: its model may be the checkpoint's all the same. Entries left reading alike
/// are told apart by what the release states besides its weights: `ruled_out`,
/// asked only then, says an entry's statement of its tokenizer refuses the
/// release's own. Those still left are refused, listed.
pub fn identify_entry<'a>(
    programs: impl IntoIterator<Item = (&'a str, Program)>,
    source: &ztensor::Source,
    metadata: &Metadata,
    ruled_out: impl Fn(&Program) -> bool,
    platform: Platform,
) -> Result<Identified, Unidentified> {
    let _shared = Shared::over(source);
    let mut reading: Vec<Reading> = Vec::new();
    // An entry that fits as far as it was asked and is refused whole comes
    // closer than any that does not fit.
    let mut refused: Option<(String, String)> = None;
    let mut unfit: Vec<(&str, Program)> = Vec::new();
    for (entry, program) in programs {
        match program.fits(source) {
            Fit::Foreign => {}
            Fit::Misfit(_) => match sized(entry, &program, source, metadata, platform) {
                Some(Ok(read)) => reading.push(read),
                Some(Err(why)) => {
                    refused.get_or_insert(why);
                    unfit.push((entry, program));
                }
                None => unfit.push((entry, program)),
            },
            Fit::Likely => {
                // A family is held to try its other sizes should this one be
                // refused whole (its first tensors may fit at another size).
                let again = (program.args().get("size").is_none() && !program.sizes().is_empty())
                    .then(|| program.with_args(program.args()).ok())
                    .flatten();
                match read_whole(entry, program, source, metadata, platform) {
                    Ok(read) => reading.push(read),
                    Err(why) => {
                        refused.get_or_insert((entry.to_string(), why));
                        if let Some(Some(Ok(read))) = again
                            .as_ref()
                            .map(|p| sized(entry, p, source, metadata, platform))
                        {
                            reading.push(read);
                        }
                    }
                }
            }
        }
    }
    let within: Vec<(String, String)> = reading
        .iter()
        .filter_map(|part| {
            let whole = reading.iter().find(|whole| {
                part.reads.len() < whole.reads.len() && part.reads.is_subset(&whole.reads)
            })?;
            Some((part.served.name.clone(), whole.served.name.clone()))
        })
        .collect();
    let mut found: Vec<Deployment> = reading
        .into_iter()
        .map(|read| read.served)
        .filter(|served| !within.iter().any(|(part, _)| *part == served.name))
        .collect();
    if found.len() > 1 {
        let kept: Vec<Deployment> = found
            .iter()
            .filter(|served| !served.program().is_some_and(|s| ruled_out(&s.program)))
            .cloned()
            .collect();
        if !kept.is_empty() {
            found = kept;
        }
    }
    match found.len() {
        0 => Err(Unidentified::None {
            closest: refused
                .or_else(|| nearest(&unfit, source))
                .or_else(|| refusing(&unfit, source)),
        }),
        1 => Ok(Identified {
            served: found.remove(0),
            within,
        }),
        _ => Err(Unidentified::Several {
            entries: found.into_iter().map(|d| d.name).collect(),
        }),
    }
}

/// A family's entry whose default size misfits `source`, read at the first
/// other of its sizes (`SIZES`) that fits: that size read whole
/// (`lfm2_moe(size=24b_a2b)`), or the first size refused whole and why.
/// None where its arguments name a size, it states none, or none fits.
fn sized(
    entry: &str,
    program: &Program,
    source: &ztensor::Source,
    metadata: &Metadata,
    platform: Platform,
) -> Option<Result<Reading, (String, String)>> {
    if program.args().get("size").is_some() {
        return None;
    }
    let mut refused = None;
    for size in program.sizes() {
        let args = program.args().clone().with("size", poem::Arg::Str(size));
        let Ok(at) = program.with_args(&args) else {
            continue;
        };
        if at.fits(source) != Fit::Likely {
            continue;
        }
        let name = crate::catalog::program_spelling(entry, &args);
        match read_whole(&name, at, source, metadata, platform) {
            Ok(read) => return Some(Ok(read)),
            Err(why) => refused = refused.or(Some((name, why))),
        }
    }
    refused.map(Err)
}

/// Of `programs`, none fitting `source`, the one holding the largest share
/// of its weights there, and the first it misses.
fn nearest(programs: &[(&str, Program)], source: &ztensor::Source) -> Option<(String, String)> {
    let mut nearest: Option<(f64, String, String)> = None;
    for (entry, program) in programs {
        let Ok(Some(holding)) = program.held_of(source) else {
            continue;
        };
        #[allow(clippy::cast_precision_loss, reason = "counts of a model's weights")]
        let near = holding.held as f64 / holding.weights.max(1) as f64;
        if let Some(missed) = holding.missed
            && holding.held > 0
            && nearest.as_ref().is_none_or(|(best, ..)| near > *best)
        {
            nearest = Some((near, (*entry).to_string(), missed));
        }
    }
    nearest.map(|(_, entry, missed)| (entry, missed))
}

/// The first of `programs` whose format recognizes `source` and refuses it,
/// and why.
fn refusing(programs: &[(&str, Program)], source: &ztensor::Source) -> Option<(String, String)> {
    programs.iter().find_map(|(entry, program)| {
        let why = program.held_of(source).err()?;
        Some(((*entry).to_string(), format!("{why:#}")))
    })
}

/// The entry `entry` over `source` as an import reads it, every plane of it
/// planned; or why it is refused.
fn read_whole(
    entry: &str,
    program: Program,
    source: &ztensor::Source,
    metadata: &Metadata,
    platform: Platform,
) -> Result<Reading, String> {
    let of_a_part: Vec<String> = program
        .parts()
        .flat_map(|part| program.fields_of(part))
        .map(ToString::to_string)
        .collect();
    let of_a_part = |name: &str| {
        of_a_part.iter().any(|field| {
            name.strip_prefix(field.as_str())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
        })
    };
    let served =
        Deployment::of_program(program, entry, source, None, None, 1, 1).map_err(|why| why.0)?;
    let contract = served
        .contract(source, platform)
        .map_err(|why| why.to_string())?;
    checkpoint::plan::compile(metadata, &contract, importing()).map_err(|why| why.to_string())?;
    let reads = contract
        .tensors
        .iter()
        .filter(|t| !of_a_part(&t.name))
        .flat_map(|t| t.expr.sources())
        .map(str::to_string)
        .collect();
    Ok(Reading { served, reads })
}

/// The target an import plans for: every relayout an import makes allowed, as
/// a checkpoint's codes are tiled once, on the way in.
fn importing() -> checkpoint::plan::StorageTarget {
    checkpoint::plan::StorageTarget {
        tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
        ..checkpoint::plan::StorageTarget::default()
    }
}
