//! Which model entry reads a checkpoint nothing named one for: told from the
//! names and shapes its headers state and the configuration facts each
//! entry states of itself (`checkpoint(..., states = ...)`), and never by a guess
//! between entries, or sizes of one, that read it alike.

use std::collections::BTreeSet;

use checkpoint::file::Metadata;
use poem::args::DTYPES;
use poem::import::format::{CHAT_TEMPLATE, Key, Stated, telling};
use poem::star::{Fit, Knobs, Program, Shared};

use crate::catalog::Deployment;

/// Why no one entry was picked for a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unidentified {
    /// No entry finds every weight it needs. The one that came closest and
    /// what it misses, where any reads the checkpoint's format at all.
    None { closest: Option<(String, String)> },
    /// No entry reads a release at all: none has an importer beside it.
    NoImporters,
    /// Several read it alike, each by its stem; `lacks`, where it is none of
    /// the checkpoint's, what each two of them are told apart by.
    Several {
        entries: Vec<String>,
        lacks: Option<&'static str>,
    },
    /// The importer of `entry` stopped by a fault of its own, `why`, over a
    /// checkpoint of the format it reads: whether it is that one's is not
    /// known. `read_by` is what reads it all the same, where one does;
    /// `named`, that the size it stopped at was named.
    Broken {
        entry: String,
        why: String,
        read_by: Option<String>,
        named: bool,
    },
    /// The size it was named to be, `named`, is not the checkpoint's: `why`,
    /// and those of its family's sizes that read it, `told`.
    Misnamed {
        named: String,
        why: String,
        told: Vec<String>,
    },
}

impl std::fmt::Display for Unidentified {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoImporters => write!(
                f,
                "no model entry has an importer beside it, so none reads a release: they are the \
                 `importers/` next to the directory of models"
            ),
            Self::Broken {
                entry,
                why,
                read_by,
                named,
            } => {
                write!(
                    f,
                    "the importer of `{entry}` stops by a fault of its own, so whether this \
                     checkpoint is that one's is not known"
                )?;
                if let Some(other) = read_by {
                    write!(f, " (`{other}` reads it)")?;
                }
                if !named {
                    write!(f, "; name what it is with `--arch` (and `-a size=`)")?;
                }
                write!(f, ": {why}")
            }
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
            Self::Misnamed { named, why, told } => {
                let told: Vec<String> = told.iter().map(|size| format!("`{size}`")).collect();
                write!(
                    f,
                    "the checkpoint is no `{named}`: {why}. By its weights it is {}: name that \
                     size, or none",
                    told.join(" or ")
                )
            }
            Self::Several { entries, lacks } => {
                write!(
                    f,
                    "several model entries read this checkpoint alike, and nothing it states \
                     tells which it is: {}",
                    entries
                        .iter()
                        .map(|e| format!("`{e}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )?;
                match lacks {
                    Some(lacks) => write!(f, "; {lacks}, and it tells these apart"),
                    None => Ok(()),
                }
            }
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
            Self::None { .. } | Self::NoImporters | Self::Misnamed { .. } | Self::Broken { .. } => {
                self.to_string()
            }
            Self::Several { entries, .. } => std::iter::once(format!("{self}; name one:"))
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
    /// Whether the checkpoint holds tensors it does not read.
    leaves: bool,
    /// Its family's entry and program, where it is that one's default size.
    default: Option<(String, Program)>,
}

/// An entry, at a size its importer stopped at by a fault of its own: the
/// entry, the size's name and the error.
type Broke = (String, String, String);

/// The refusal of `found`, what reads a checkpoint, by its entry, where the
/// importer of another broke over it: it may be that one's. None where all
/// that broke are other sizes of its own entry and it leaves no tensor unread.
/// `named`: the size was.
fn broken(broke: &[Broke], found: Option<(&str, &Reading)>, named: bool) -> Option<Unidentified> {
    let (_, name, why) = (broke.iter())
        .find(|(of, ..)| found.is_none_or(|(entry, read)| read.leaves || of != entry))?;
    Some(Unidentified::Broken {
        entry: name.clone(),
        why: why.clone(),
        read_by: found.map(|(_, read)| read.served.name.clone()),
        named,
    })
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
/// release's own. One whose import names files of its release that all lie in
/// the checkpoint's folder (`held`) goes before those that name none
/// ([`files_tell`]). Those still left are refused, listed. So is any where the
/// importer of another entry stops by a fault of its own: nothing it says is
/// known, and the checkpoint may be that one's.
pub fn identify_entry<'a>(
    programs: impl IntoIterator<Item = (&'a str, Program)>,
    source: &ztensor::Source,
    metadata: &Metadata,
    held: impl Fn(&str) -> bool,
    ruled_out: impl Fn(&Program) -> bool,
) -> Result<Identified, Unidentified> {
    let _shared = Shared::over(source);
    let mut reading: Vec<Reading> = Vec::new();
    // An entry that fits as far as it was asked and is refused whole comes
    // closer than any that does not fit.
    let mut refused: Option<(String, String)> = None;
    let mut unfit: Vec<(&str, Program)> = Vec::new();
    let mut broke: Vec<Broke> = Vec::new();
    let mut reads_releases = false;
    for (entry, program) in programs {
        reads_releases |= program.reads_releases();
        let tried = telling(|| sizes_reading(entry, &program, source, metadata, false));
        if tried.reading.is_empty() && (tried.misfit || tried.refused.is_some()) {
            unfit.push((entry, program));
        }
        reading.extend(tried.reading);
        refused = refused.or(tried.refused);
        broke.extend(tried.broke);
    }
    match told(reading, metadata, held, ruled_out) {
        Ok(Some((mut found, within))) => {
            let entry = found.served.origin_name();
            let entry = entry.strip_suffix(".poem").unwrap_or(entry);
            if let Some(why) = broken(&broke, Some((entry, &found)), false) {
                return Err(why);
            }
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
        Ok(None) => Err(
            broken(&broke, None, false).unwrap_or_else(|| Unidentified::None {
                closest: refused
                    .or_else(|| nearest(&unfit, source))
                    .or_else(|| refusing(&unfit, source)),
            }),
        ),
        Err(several) => Err(broken(&broke, None, false).unwrap_or(several)),
    }
}

/// The arguments `program` (the entry `entry`) reads `source` under where its
/// own leave its size or a form of it untold, as [`identify_entry`] tells
/// them; None where those are its own, and where it reads `source` under
/// none, which an import of it then says. An import that `recodes` lays out
/// every weight anew: its forms are tried last to first ([`Program::forms`]).
///
/// # Errors
///
/// Several sizes read it alike and serve it otherwise; its own arguments
/// name a size, and the checkpoint's weights tell another ([`misnamed`]); or
/// its importer stops by a fault of its own, at the size named, or at another
/// than one that leaves tensors unread.
pub fn args_told(
    entry: &str,
    program: &Program,
    source: &ztensor::Source,
    metadata: &Metadata,
    recodes: bool,
    held: impl Fn(&str) -> bool,
    ruled_out: impl Fn(&Program) -> bool,
) -> Result<Option<poem::Args>, Unidentified> {
    let _shared = Shared::over(source);
    let tried = match program.names_size() {
        true => sizes_reading(entry, program, source, metadata, recodes),
        false => telling(|| sizes_reading(entry, program, source, metadata, recodes)),
    };
    if tried.reading.is_empty()
        && let Some(why) = broken(&tried.broke, None, program.names_size())
    {
        return Err(why);
    }
    if program.names_size()
        && let Some(why) = misnamed(entry, program, &tried, source, metadata, recodes)
    {
        return Err(why);
    }
    let found = told(tried.reading, metadata, held, ruled_out)?;
    if let Some(why) = broken(
        &tried.broke,
        found.as_ref().map(|(found, _)| (entry, found)),
        program.names_size(),
    ) {
        return Err(why);
    }
    // The precisions its products were told are its codes', which an import
    // may lay out anew: whoever serves it as stored is told them again.
    let own = |args: &poem::Args| {
        (args.iter())
            .filter(|(key, _)| !DTYPES.contains(key) || program.args().get(key).is_some())
            .fold(poem::Args::new(), |own, (key, value)| {
                own.with(key, value.clone())
            })
    };
    Ok((found.filter(|(found, _)| found.default.is_none()))
        .map(|(found, _)| own(found.served.program().program.args()))
        .filter(|args| args != program.args()))
}

/// Why the size `program` (the entry `entry`) is named to be is not that of
/// `source`, which it reads as `tried` says: another of its family's reads all
/// this one does and weights it leaves out, or reads the checkpoint where this
/// one does not. None where no other does, two of one shape among them: what a
/// configuration states tells those apart, and an import told otherwise warns.
fn misnamed(
    entry: &str,
    program: &Program,
    tried: &Tried,
    source: &ztensor::Source,
    metadata: &Metadata,
    recodes: bool,
) -> Option<Unidentified> {
    let named = tried.reading.first();
    let left = |read: &Reading| source.names().any(|name| !read.reads.contains(name));
    if !named.is_none_or(left) {
        return None;
    }
    let unnamed = (program.args().iter())
        .filter(|(key, _)| *key != "size")
        .fold(poem::Args::new(), |args, (key, value)| {
            args.with(key, value.clone())
        });
    let family = program.with_args(&unnamed).ok()?;
    let mut others = telling(|| sizes_reading(entry, &family, source, metadata, recodes)).reading;
    let past = |read: &Reading, other: &Reading| {
        read.reads.len() < other.reads.len() && read.reads.is_subset(&other.reads)
    };
    if let Some(named) = named {
        others.retain(|other| past(named, other));
    }
    let most: Vec<&Reading> = (others.iter())
        .filter(|read| !others.iter().any(|other| past(read, other)))
        .collect();
    let first = most.first()?;
    let why = match named {
        Some(named) => {
            const SHOWN: usize = 4;
            let left: Vec<&String> = first.reads.difference(&named.reads).collect();
            let shown: Vec<String> =
                (left.iter().take(SHOWN).map(|name| format!("`{name}`"))).collect();
            let more = match left.len().saturating_sub(SHOWN) {
                0 => String::new(),
                more => format!(" and {more} more"),
            };
            format!(
                "it holds {} tensor(s) that size leaves out ({}{more})",
                left.len(),
                shown.join(", ")
            )
        }
        None => match (&program.fits(source), &tried.refused) {
            (Fit::Misfit(why), _) | (_, Some((_, why))) => why.clone(),
            _ => return None,
        },
    };
    Some(Unidentified::Misnamed {
        named: crate::catalog::program_spelling(entry, program.args()),
        why: why.trim_end_matches('.').to_string(),
        told: (most.iter().map(|read| read.served.name.clone())).collect(),
    })
}

/// The other sizes of `program`, the entry `entry` at the size a checkpoint
/// was told to be, that only the chat template it states tells it from: of its
/// shapes, and stating nothing else it does not.
#[must_use]
pub fn told_from_by_template(entry: &str, program: &Program) -> Vec<String> {
    let template = Key::Config(CHAT_TEMPLATE.to_string());
    let states = |program: &Program| program.states().unwrap_or_default();
    let shapes = |program: &Program| {
        let weights = program.declared_weights(&Knobs::default(), &[]).ok()?;
        let mut shapes: Vec<_> = weights.into_iter().map(|w| (w.name, w.shape)).collect();
        shapes.sort();
        Some(shapes)
    };
    let own = states(program);
    let by_template_alone = |other: &Program| {
        (own.iter().zip(&states(other))).any(|(ours, theirs)| {
            let mut apart = (ours.iter())
                .filter(|one| theirs.iter().any(|other| one.excludes(other)))
                .peekable();
            apart.peek().is_some() && apart.all(|one| one.key == template)
        })
    };
    let size = program.argument("size").cloned();
    (program.sizes().into_iter())
        .map(poem::Arg::Str)
        .filter(|other| Some(other) != size.as_ref())
        .filter_map(|size| {
            let args = program.args().clone().with("size", size);
            let other = program.with_args(&args).ok()?;
            (by_template_alone(&other) && shapes(&other) == shapes(program))
                .then(|| crate::catalog::program_spelling(entry, &args))
        })
        .collect()
}

/// A draft head `source` holds and `program`'s read of it, `contract`, leaves
/// out: the word its family's `drafter` argument takes it by, at the size
/// `program` is or, that not `size_named`, another; and the parts it is then
/// served without. None where the family has no such argument.
#[must_use]
pub fn head_left(
    program: &Program,
    source: &ztensor::Source,
    contract: &checkpoint::contract::ModelContract,
    size_named: bool,
) -> Option<(String, Vec<String>)> {
    if program.args().get("drafter").is_some() {
        return None;
    }
    // A release holds a head's tensors under its word.
    let under = |name: &str| name.split('.').next().unwrap_or(name).to_string();
    let read: BTreeSet<String> = (contract.tensors.iter())
        .flat_map(|tensor| tensor.expr.sources())
        .map(under)
        .collect();
    let left: BTreeSet<String> = source.names().map(under).collect();
    let mut sizes: Vec<Option<poem::Arg>> = vec![None];
    if !size_named {
        sizes.extend((program.sizes().into_iter()).map(|size| Some(poem::Arg::Str(size))));
    }
    left.difference(&read).find_map(|word| {
        let head = program.args().clone();
        let head = head.with("drafter", poem::Arg::Str(word.clone()));
        let taken = sizes.iter().find_map(|size| {
            let args = match size {
                Some(size) => head.clone().with("size", size.clone()),
                None => head.clone(),
            };
            let taking = program.with_args(&args).ok()?;
            (taking.fits(source) == Fit::Likely).then(|| taking.live_parts(source).ok())?
        });
        let taken = taken.filter(|parts| parts.contains(word))?;
        let own = program.live_parts(source).unwrap_or_default();
        Some((word.clone(), own.difference(&taken).cloned().collect()))
    })
}

/// The one of `reading` that reads the checkpoint, and those left out for
/// reading a piece of it; or several nothing tells apart, refused.
fn told(
    mut reading: Vec<Reading>,
    metadata: &Metadata,
    held: impl Fn(&str) -> bool,
    ruled_out: impl Fn(&Program) -> bool,
) -> Result<Option<(Reading, Within)>, Unidentified> {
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
    let by_files = |read: &Reading| files_tell(&read.served.program().program, &held);
    if reading.iter().any(by_files) {
        reading.retain(by_files);
    }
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
        _ => {
            let of_a_folder = |format| format != checkpoint::types::CheckpointFormat::Gguf;
            let lacks = if metadata.files.iter().all(|file| of_a_folder(file.format)) {
                "`chat_template.jinja` is not in the folder"
            } else {
                "the file states no chat template"
            };
            Err(Unidentified::Several {
                lacks: templates_tell(&reading).then_some(lacks),
                entries: reading.into_iter().map(|read| read.served.name).collect(),
            })
        }
    }
}

/// Whether no chat template is of two of `reading`: a checkpoint they all
/// read then states none.
fn templates_tell(reading: &[Reading]) -> bool {
    let template = Key::Config(CHAT_TEMPLATE.to_string());
    let stated: Vec<Vec<Stated>> = (reading.iter())
        .map(|read| {
            let formats = read.served.program().program.states().unwrap_or_default();
            (formats.into_iter().flatten())
                .filter(|stated| stated.key == template)
                .collect()
        })
        .collect();
    (stated.iter().enumerate()).all(|(at, ours)| {
        (stated[..at].iter())
            .all(|theirs| (ours.iter()).any(|one| theirs.iter().any(|other| one.excludes(other))))
    })
}

/// The names many releases keep their weights under: none tells one.
const COMMON: [&str; 4] = [
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
];

/// Whether the files `program`'s import names tell a folder that `held` says
/// holds a file or not to be its release: each its release's own is there, and
/// one at least is of a name of its own.
pub fn files_tell(program: &Program, held: impl Fn(&str) -> bool) -> bool {
    let own: Vec<&Vec<String>> = (program.checkpoint_files().unwrap_or_default().iter())
        .filter(|names| !names.iter().any(|at| program.elsewhere(at, at).is_some()))
        .collect();
    own.iter()
        .any(|names| !(names.iter()).any(|name| COMMON.contains(&name.as_str())))
        && (own.iter()).all(|names| names.iter().any(|file| held(file)))
}

/// Whether `program` names a file it is read from that is none of the
/// checkpoint's: a release of several checkpoints beside each other, each a
/// size's, is of the size whose file is read.
fn reads_elsewhere(program: &Program, metadata: &Metadata) -> bool {
    let held = |file: &String| {
        (metadata.files.iter()).any(|held| std::path::Path::new(&held.path).ends_with(file))
    };
    // (an index names files, and is none of them)
    let read = program.files_read(|name| held(&name.to_string()));
    !(read.unwrap_or_default().iter())
        .filter(|names| !(names.iter()).any(|n| n.ends_with(checkpoint::file::read::INDEX)))
        .all(|names| names.iter().any(held))
}

/// The entry `entry` over a checkpoint, at each of its sizes.
struct Tried {
    /// Those that read it whole, one of any that serve it alike.
    reading: Vec<Reading>,
    /// Those its importer stopped at by a fault of its own.
    broke: Vec<Broke>,
    /// The first size that fits and is refused whole, and why.
    refused: Option<(String, String)>,
    /// Whether its format is one of the entry's, and its shapes no size's.
    misfit: bool,
}

/// `entry` over `source` at every size its family states (`SIZES`), or as
/// its arguments leave it where they name one or it states none, each in the
/// first of its forms (`FORMS`) that reads it, or the last where the import
/// `recodes`. Its default
/// size goes by the entry's own name, any other by that and its size
/// (`lfm2_moe(size=24b_a2b)`).
fn sizes_reading(
    entry: &str,
    program: &Program,
    source: &ztensor::Source,
    metadata: &Metadata,
    recodes: bool,
) -> Tried {
    let mut tried = Tried {
        reading: Vec::new(),
        broke: Vec::new(),
        refused: None,
        misfit: false,
    };
    let mut read = |name: &str, program: Program| match program.fits(source) {
        Fit::Foreign => None,
        Fit::Misfit(_) => {
            tried.misfit = true;
            None
        }
        Fit::Broken(why) => {
            (tried.broke).push((entry.to_string(), name.to_string(), why));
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
    for (form, mut values) in program.forms() {
        if program.args().get(&form).is_some() {
            continue;
        }
        if recodes {
            values.reverse();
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
        .canonical_contract(source)
        .map_err(|why| why.to_string())?;
    checkpoint::plan::compile(metadata, &contract, importing()).map_err(|why| why.to_string())?;
    whole(&served.program().program, source, &contract)?;
    let read: BTreeSet<&str> = (contract.tensors.iter())
        .flat_map(|t| t.expr.sources())
        .collect();
    let leaves = source.names().any(|name| !read.contains(name));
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
        leaves,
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
