//! Which model entry reads a checkpoint nothing named one for: told from the
//! names and shapes its headers state and the configuration facts each
//! entry states of itself (`checkpoint(..., states = ...)`), and never by a guess
//! between entries, or sizes of one, that read it alike.

use std::collections::BTreeSet;

use checkpoint::file::Metadata;
use poem::import::format::telling;
use poem::star::{Fit, Program, Shared};

use crate::catalog::Deployment;

/// Why no one entry was picked for a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unidentified {
    /// No entry finds every weight it needs. The one that came closest and
    /// what it misses, where any reads the checkpoint's format at all.
    None { closest: Option<(String, String)> },
    /// No entry reads a release at all: none has an importer beside it.
    NoImporters,
    /// Several read it alike, each by its stem.
    Several { entries: Vec<String> },
}

impl std::fmt::Display for Unidentified {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoImporters => write!(
                f,
                "no model entry has an importer beside it, so none reads a release: they are the \
                 `importers/` next to the directory of models"
            ),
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
            Self::None { .. } | Self::NoImporters => self.to_string(),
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
    /// Its family's entry and program, where it is that one's default size.
    default: Option<(String, Program)>,
}

/// The entries that read a piece of what another reads whole, each with that
/// one.
type Within = Vec<(String, String)>;

/// What was identified: the deployment, and the entries left out for reading
/// a piece of what it reads whole, each with the one that does.
pub struct Identified {
    pub served: Deployment,
    pub within: Within,
}

/// The one of `programs` (each under its entry's stem) that reads `source`
/// (a checkpoint, no artifact, described by `metadata`), serving it as it is
/// stored.
///
/// Every entry is first asked, at each of its sizes, whether it fits, which
/// its first tensor of another shape answers, and only those that may are
/// tried whole. A checkpoint two sizes read alike is one's where what it states
/// contradicts the other (`states`); where nothing does and the two serve it
/// otherwise, it is refused, both named.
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
) -> Result<Identified, Unidentified> {
    let _shared = Shared::over(source);
    let mut reading: Vec<Reading> = Vec::new();
    // An entry that fits as far as it was asked and is refused whole comes
    // closer than any that does not fit.
    let mut refused: Option<(String, String)> = None;
    let mut unfit: Vec<(&str, Program)> = Vec::new();
    let mut reads_releases = false;
    for (entry, program) in programs {
        reads_releases |= program.reads_releases();
        let tried = telling(|| sizes_reading(entry, &program, source, metadata));
        if tried.reading.is_empty() && (tried.misfit || tried.refused.is_some()) {
            unfit.push((entry, program));
        }
        reading.extend(tried.reading);
        refused = refused.or(tried.refused);
    }
    match told(reading, metadata, ruled_out) {
        Ok(Some((mut found, within))) => {
            // Told to be its family's default, it goes by the entry alone.
            if let Some(entry) = found.default.take()
                && let Ok(read) = (entry.1.with_args(entry.1.args()))
                    .map_err(|why| format!("{why:#}"))
                    .and_then(|program| read_whole(&entry.0, program, source, metadata))
            {
                found = read;
            }
            Ok(Identified {
                served: found.served,
                within,
            })
        }
        Ok(None) if !reads_releases => Err(Unidentified::NoImporters),
        Ok(None) => Err(Unidentified::None {
            closest: refused
                .or_else(|| nearest(&unfit, source))
                .or_else(|| refusing(&unfit, source)),
        }),
        Err(entries) => Err(Unidentified::Several { entries }),
    }
}

/// The arguments `program` (the entry `entry`) reads `source` under where its
/// own leave its size or a form of it untold, as [`identify_entry`] tells
/// them; None where those are its own, and where it reads `source` under
/// none, which an import of it then says.
///
/// # Errors
///
/// Several sizes read it alike and serve it otherwise.
pub fn args_told(
    entry: &str,
    program: &Program,
    source: &ztensor::Source,
    metadata: &Metadata,
    ruled_out: impl Fn(&Program) -> bool,
) -> Result<Option<poem::Args>, Unidentified> {
    let _shared = Shared::over(source);
    let tried = match program.names_size() {
        true => sizes_reading(entry, program, source, metadata),
        false => telling(|| sizes_reading(entry, program, source, metadata)),
    };
    let found = told(tried.reading, metadata, ruled_out);
    let found = found.map_err(|entries| Unidentified::Several { entries })?;
    Ok((found.filter(|(found, _)| found.default.is_none()))
        .map(|(found, _)| found.served.program().program.args().clone())
        .filter(|args| args != program.args()))
}

/// The one of `reading` that reads the checkpoint, and those left out for
/// reading a piece of it; or the names of several nothing tells apart.
fn told(
    mut reading: Vec<Reading>,
    metadata: &Metadata,
    ruled_out: impl Fn(&Program) -> bool,
) -> Result<Option<(Reading, Within)>, Vec<String>> {
    let within: Within = reading
        .iter()
        .filter_map(|part| {
            let whole = reading.iter().find(|whole| {
                part.reads.len() < whole.reads.len() && part.reads.is_subset(&whole.reads)
            })?;
            Some((part.served.name.clone(), whole.served.name.clone()))
        })
        .collect();
    reading.retain(|read| !within.iter().any(|(part, _)| *part == read.served.name));
    if reading.len() > 1 {
        let refused: Vec<bool> = (reading.iter())
            .map(|read| &read.served.program().program)
            .map(|program| reads_elsewhere(program, metadata) || ruled_out(program))
            .collect();
        if refused.contains(&false) {
            let mut refused = refused.into_iter();
            reading.retain(|_| refused.next() == Some(false));
        }
    }
    match reading.len() {
        0 => Ok(None),
        1 => Ok(Some((reading.remove(0), within))),
        _ => Err(reading.into_iter().map(|read| read.served.name).collect()),
    }
}

/// Whether `program` names a file it is read from that is none of the
/// checkpoint's: a release of several checkpoints beside each other, each a
/// size's, is of the size whose file is read.
fn reads_elsewhere(program: &Program, metadata: &Metadata) -> bool {
    let held = |file: &String| {
        (metadata.files.iter()).any(|held| std::path::Path::new(&held.path).ends_with(file))
    };
    !(program.checkpoint_files().unwrap_or_default().iter()).all(held)
}

/// The entry `entry` over a checkpoint, at each of its sizes.
struct Tried {
    /// Those that read it whole, one of any that serve it alike.
    reading: Vec<Reading>,
    /// The first size that fits and is refused whole, and why.
    refused: Option<(String, String)>,
    /// Whether its format is one of the entry's, and its shapes no size's.
    misfit: bool,
}

/// `entry` over `source` at every size its family states (`SIZES`), or as
/// its arguments leave it where they name one or it states none, each in the
/// first of its forms (`FORMS`) that reads it. Its default
/// size goes by the entry's own name, any other by that and its size
/// (`lfm2_moe(size=24b_a2b)`).
fn sizes_reading(
    entry: &str,
    program: &Program,
    source: &ztensor::Source,
    metadata: &Metadata,
) -> Tried {
    let mut tried = Tried {
        reading: Vec::new(),
        refused: None,
        misfit: false,
    };
    let mut read = |name: &str, program: Program| match program.fits(source) {
        Fit::Foreign => None,
        Fit::Misfit(_) => {
            tried.misfit = true;
            None
        }
        Fit::Likely => match read_whole(name, program, source, metadata) {
            Ok(read) => Some(read),
            Err(why) => {
                tried.refused.get_or_insert((name.to_string(), why));
                None
            }
        },
    };
    // Every way its forms may be told, those named first tried first.
    let mut forms = vec![poem::Args::new()];
    for (form, values) in program.forms() {
        if program.args().get(&form).is_some() {
            continue;
        }
        forms = (values.iter())
            .flat_map(|value| {
                let of = |told: &poem::Args| told.clone().with(&form, value.clone());
                forms.iter().map(of).collect::<Vec<_>>()
            })
            .collect();
    }
    let sizes = match program.args().get("size") {
        Some(_) => Vec::new(),
        None => program.sizes(),
    };
    let sized: Vec<poem::Args> = match sizes.is_empty() {
        true => vec![program.args().clone()],
        false => (sizes.into_iter())
            .map(|size| program.args().clone().with("size", poem::Arg::Str(size)))
            .collect(),
    };
    let mut kept: Vec<(Option<String>, Reading)> = Vec::new();
    for args in sized {
        let formed = forms.iter().find_map(|form| {
            // One that is the entry's default is not spelled.
            let told = (form.iter()).filter(|(k, v)| program.argument(k) != Some(*v));
            let args = told.fold(args.clone(), |a, (k, v)| a.with(k, v.clone()));
            let at = program.with_args(&args).ok()?;
            read(&crate::catalog::program_spelling(entry, &args), at)
        });
        let Some(mut found) = formed else {
            continue;
        };
        // Two sizes of one shape are compared: any other reads elsewhere.
        let alike = kept.iter().any(|(_, other)| other.reads == found.reads);
        let serves = |reading: &Reading| reading.served.program().program.serves().ok();
        let mut held = None;
        if alike {
            held = serves(&found);
            for (known, other) in &mut kept {
                if known.is_none() {
                    *known = serves(other);
                }
            }
            if held.is_some() && kept.iter().any(|(known, _)| *known == held) {
                continue;
            }
        }
        let own = program.args();
        let of = found.served.program().program.args();
        let default = (of.iter())
            .all(|(k, v)| own.get(k) == Some(v) || (k == "size" && program.argument(k) == Some(v)));
        if default {
            found.default = (program.with_args(own).ok()).map(|p| (entry.to_string(), p));
        }
        kept.push((held, found));
    }
    tried.reading = kept.into_iter().map(|(_, reading)| reading).collect();
    tried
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
        .canonical_contract(source, None)
        .map_err(|why| why.to_string())?;
    checkpoint::plan::compile(metadata, &contract, importing()).map_err(|why| why.to_string())?;
    whole(&served.program().program, source, &contract)?;
    let reads = contract
        .tensors
        .iter()
        .filter(|t| !of_a_part(&t.name))
        .flat_map(|t| t.expr.sources())
        .map(str::to_string)
        .collect();
    Ok(Reading {
        served,
        reads,
        default: None,
    })
}

/// Refuses a checkpoint holding layers past those `contract`, `program`'s
/// read of it, takes: another model's, of which this would be the first ones.
///
/// # Errors
///
/// It holds some, named.
pub fn whole(
    program: &Program,
    source: &ztensor::Source,
    contract: &checkpoint::contract::ModelContract,
) -> Result<(), String> {
    let left = (program.left_past(source, contract)).map_err(|why| format!("{why:#}"))?;
    let Some(first) = left.first() else {
        return Ok(());
    };
    Err(format!(
        "the checkpoint holds {} tensor(s) of layers past the last this size reads, `{first}` the \
         first: it is another size's",
        left.len()
    ))
}

/// The target an import plans for: every relayout an import makes allowed, as
/// a checkpoint's codes are tiled once, on the way in.
fn importing() -> checkpoint::plan::StorageTarget {
    checkpoint::plan::StorageTarget {
        tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
        ..checkpoint::plan::StorageTarget::default()
    }
}
