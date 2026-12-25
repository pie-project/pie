#![allow(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use checkpoint::contract::ModelContract;
use checkpoint::file::serve::Artifact;
use checkpoint::stream::Digesting;
use poem_ir::Trace;
use ztensor::DigestAlgorithm;

#[derive(Clone)]
pub struct Serving {
    artifact: Arc<Artifact>,
    /// Each param's stored plane, where the load reads it as stored: none
    /// for one the contract derives or re-encodes, which lands through it.
    names: Arc<[Option<String>]>,
    path: PathBuf,
}

impl std::fmt::Debug for Serving {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Serving")
            .field("path", &self.path)
            .field("planes", &self.names.len())
            .finish()
    }
}

impl Serving {
    #[must_use]
    /// The artifact at `path` served as stored, where every plane the trace
    /// reads lies in an object whose blocks state their digests: a restore
    /// verifies what it lands block by block. A file without them is no
    /// serving artifact, and its load goes through the contract.
    pub fn open(path: &Path, trace: &Trace, contract: &ModelContract) -> Option<Serving> {
        let artifact = Artifact::open(path).ok()?;
        let names: Vec<Option<String>> = trace
            .params
            .iter()
            .map(|param| contract.stored_plane(&param.name).map(str::to_string))
            .collect();
        // A plane the file holds is restored block by block, so it lies in
        // an object stating its block digests; a plane it does not hold
        // (one the plan joins, say) is no restore's, and whether the
        // file holds what a load asks is `holds`' to say.
        let digested = names.iter().flatten().all(|name| {
            artifact
                .locate(name)
                .map_or(true, |located| artifact.blocks(&located.object).is_ok())
        });
        digested.then(|| Serving {
            artifact: Arc::new(artifact),
            names: names.into(),
            path: path.to_path_buf(),
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub fn plane(&self, id: u32) -> Option<&[u8]> {
        let name = self.name(id)?;
        self.artifact.plane(name).ok()
    }

    /// Whether the file holds each of `params` as the trace reads it: a
    /// plane of exactly `bytes[param]` bytes, which a pool slot can be
    /// filled from where it lies.
    #[must_use]
    pub fn holds(&self, params: &[usize], bytes: &[u64]) -> bool {
        params.iter().all(|&param| {
            u32::try_from(param)
                .ok()
                .and_then(|id| self.plane(id))
                .is_some_and(|plane| Some(&(plane.len() as u64)) == bytes.get(param))
        })
    }

    #[must_use]
    pub fn name(&self, id: u32) -> Option<&str> {
        self.names.get(id as usize)?.as_deref()
    }

    pub fn verify_planes(&self, params: &[u32]) -> Result<(), String> {
        let mut objects = BTreeSet::new();
        for id in params {
            let Some(name) = self.name(*id) else {
                return Err(format!(
                    "this deployment asks for param {id} and the trace it was opened with \
                     names only {}",
                    self.names.len()
                ));
            };
            let located = self
                .artifact
                .locate(name)
                .map_err(|why| format!("{}: {why}", self.path.display()))?;
            objects.insert(located.object);
        }
        let borrowed: Vec<&str> = objects.iter().map(String::as_str).collect();
        self.artifact
            .verify(&borrowed)
            .map_err(|why| format!("{}: {why}", self.path.display()))
    }
}

/// The planes a load leaves in the serving file, each block checked against
/// its digest when bytes of it are first copied out.
#[derive(Debug)]
pub struct FirstReads {
    artifact: Arc<Artifact>,
    /// Each object by where its bytes are mapped.
    objects: Vec<(Range<u64>, String)>,
    /// The blocks checked, each its object's place in `objects` and which.
    checked: BTreeSet<(usize, u64)>,
}

impl FirstReads {
    #[must_use]
    pub fn of(serving: &Serving) -> FirstReads {
        let artifact = Arc::clone(&serving.artifact);
        let mut objects: Vec<(Range<u64>, String)> = artifact
            .sequence()
            .into_iter()
            .filter_map(|name| {
                let bytes = artifact.object(name).ok()?;
                let at = bytes.as_ptr() as u64;
                Some((at..at + bytes.len() as u64, name.to_string()))
            })
            .collect();
        objects.sort_by_key(|(span, _)| span.start);
        FirstReads {
            artifact,
            objects,
            checked: BTreeSet::new(),
        }
    }

    /// Runs `copy`, which copies `spans` (`(address, bytes)`), and beside it
    /// checks the blocks of the file among them that were not yet read.
    pub fn beside<T>(
        &mut self,
        spans: impl Iterator<Item = (u64, u64)>,
        copy: impl FnOnce() -> Result<T, crate::error::Fault>,
    ) -> Result<T, crate::error::Fault> {
        let mut new = BTreeSet::new();
        let mut parts = 0usize;
        let spans: Vec<Range<u64>> = spans
            .filter(|(_, bytes)| *bytes > 0)
            .map(|(at, bytes)| at..at + bytes)
            .collect();
        let reads = checkpoint::file::serve::Reads::of(spans.clone());
        for Range { start: at, end } in spans {
            let nth = self.objects.partition_point(|(span, _)| span.end <= at);
            let Some((span, name)) = self.objects.get(nth).filter(|(span, _)| span.start <= at)
            else {
                continue;
            };
            let block = (self.artifact.blocks(name))
                .map_err(|why| crate::error::Fault::Residency(why.to_string()))?
                .block_bytes();
            let (from, upto) = (at - span.start, end - span.start - 1);
            new.extend((from / block..=upto / block).map(|which| (nth, which, block)));
        }
        let new: Vec<(usize, u64)> = new
            .into_iter()
            .filter(|&(nth, which, _)| !self.checked.contains(&(nth, which)))
            .filter(|&(nth, which, block)| {
                let object = &self.objects[nth].0;
                let from = object.start + which * block;
                let whole = reads.whole(&(from..object.end.min(from + block))) == Some(true);
                parts += usize::from(!whole);
                whole
            })
            .map(|(nth, which, _)| (nth, which))
            .collect();
        if parts > 0 {
            tracing::info!(
                "{parts} of the {} blocks of {} these weights are copied from are read in part, \
                 by a cut, and could not be checked against their digests",
                parts + new.len(),
                self.artifact.path().display(),
            );
        }
        let blocks: Vec<(&str, u64)> = new
            .iter()
            .map(|&(nth, which)| (self.objects[nth].1.as_str(), which))
            .collect();
        let artifact = &self.artifact;
        let (copied, checked) = std::thread::scope(|scope| {
            let checking = scope.spawn(|| artifact.verify_blocks(&blocks));
            (copy(), checking.join())
        });
        let checked = checked.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        checked.map_err(|why| {
            crate::error::Fault::Residency(format!(
                "a weight left in the checkpoint does not read back ({why}). {}",
                checkpoint::file::serve::rebuild(None),
            ))
        })?;
        self.checked.extend(new);
        copied
    }
}

pub struct PlaneLanding {
    pub offset: u64,
    pub len: u64,
    pub into: u64,
    pub reserved: u64,
}

pub struct Landing {
    pub object: String,
    pub at: u64,
    pub algorithm: DigestAlgorithm,
    pub blocks: Vec<(Range<u64>, Vec<u8>)>,
    pub planes: Vec<PlaneLanding>,
}

pub struct Landings {
    pub path: PathBuf,
    pub landings: Vec<Landing>,
}

impl Serving {
    pub fn covers(&self, layout: &[(u64, u64, u64, u64)]) -> Result<(), String> {
        self.refill(layout).map(drop)
    }

    pub fn refill(&self, layout: &[(u64, u64, u64, u64)]) -> Result<Landings, String> {
        let mut by_object: BTreeMap<String, Landing> = BTreeMap::new();
        for (param, into, bytes, reserved) in layout.iter().copied() {
            let id = u32::try_from(param).unwrap_or(u32::MAX);
            let Some(name) = self.name(id) else {
                return Err(format!("param {param} is past the end of this trace"));
            };
            let located = self.artifact.locate(name).map_err(|why| why.to_string())?;
            if located.plane.len != bytes {
                return Err(format!(
                    "`{name}` is {} bytes and this plan declares {bytes}; the file is another \
                     deployment's",
                    located.plane.len
                ));
            }
            if bytes > reserved {
                return Err(format!(
                    "`{name}` is {bytes} bytes and this plan reserves {reserved} for it"
                ));
            }
            let landing = match by_object.get_mut(&located.object) {
                Some(landing) => landing,
                None => {
                    let blocks = self.artifact.blocks(&located.object).map_err(|why| {
                        format!("`{name}` states no readable block digests: {why}")
                    })?;
                    by_object.insert(
                        located.object.clone(),
                        Landing {
                            object: located.object.clone(),
                            at: located.at,
                            algorithm: blocks.algorithm(),
                            blocks: blocks
                                .iter()
                                .map(|(span, digest)| (span, digest.to_vec()))
                                .collect(),
                            planes: Vec::new(),
                        },
                    );
                    by_object.get_mut(&located.object).expect("just inserted")
                }
            };
            landing.planes.push(PlaneLanding {
                offset: located.plane.offset,
                len: located.plane.len,
                into,
                reserved,
            });
        }
        Ok(Landings {
            path: self.path.clone(),
            landings: by_object.into_values().collect(),
        })
    }
}

const READERS: usize = 8;

struct Carried(*mut u8);
// SAFETY: see the type doc and `read_into`'s contract.
unsafe impl Send for Carried {}
// SAFETY: as above.
unsafe impl Sync for Carried {}

struct Work<'a> {
    object: &'a str,
    which: usize,
    at: u64,
    segments: Vec<(u64, Option<Carried>)>,
    algorithm: DigestAlgorithm,
    stated: &'a [u8],
}

impl Work<'_> {
    fn refusal(&self, path: &Path, found: &[u8]) -> String {
        format!(
            "the serving artifact {} states {} {} for block {} of {:?}, whose bytes hash to {}",
            path.display(),
            self.algorithm.as_str(),
            hex(self.stated),
            self.which,
            self.object,
            hex(found),
        )
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

enum Failed {
    Read(String),
    Rotten(String),
}

#[cfg(unix)]
fn read_exact_at(file: &std::fs::File, buf: &mut [u8], at: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, at)
}

#[cfg(windows)]
fn read_exact_at(file: &std::fs::File, buf: &mut [u8], at: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        match file.seek_read(&mut buf[done..], at + done as u64) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "the spill file ends inside a block",
                ));
            }
            Ok(n) => done += n,
            Err(why) if why.kind() == std::io::ErrorKind::Interrupted => {}
            Err(why) => return Err(why),
        }
    }
    Ok(())
}

/// # Safety
///
/// `into` must be valid for writes over every plane's reservation,
/// `plane.into .. plane.into + plane.reserved`.
pub unsafe fn read_into(refill: &Landings, into: *mut u8) -> Result<(), String> {
    let file = std::fs::File::open(&refill.path)
        .map_err(|why| format!("{}: {why}", refill.path.display()))?;
    let mut work: Vec<Work<'_>> = Vec::new();
    for landing in &refill.landings {
        for plane in &landing.planes {
            if plane.reserved > plane.len {
                let tail = usize::try_from(plane.reserved - plane.len).unwrap_or(0);
                // SAFETY: the caller guarantees `into` valid over the plane's
                // whole reservation.
                unsafe {
                    std::ptr::write_bytes(
                        into.add(usize::try_from(plane.into + plane.len).unwrap_or(usize::MAX)),
                        0,
                        tail,
                    );
                }
            }
        }
        let mut planes: Vec<&PlaneLanding> = landing.planes.iter().collect();
        planes.sort_by_key(|plane| plane.offset);
        for (which, (span, stated)) in landing.blocks.iter().enumerate() {
            let mut segments = Vec::new();
            let mut cursor = span.start;
            for plane in &planes {
                let plane_end = plane.offset + plane.len;
                if plane_end <= cursor || plane.offset >= span.end {
                    continue;
                }
                if plane.offset > cursor {
                    segments.push((plane.offset - cursor, None));
                    cursor = plane.offset;
                }
                let upto = plane_end.min(span.end);
                // SAFETY: `cursor - plane.offset < plane.len`, inside the
                // plane's reservation the caller vouches for.
                let dst = Carried(unsafe {
                    into.add(
                        usize::try_from(plane.into + (cursor - plane.offset)).unwrap_or(usize::MAX),
                    )
                });
                segments.push((upto - cursor, Some(dst)));
                cursor = upto;
            }
            if cursor < span.end {
                segments.push((span.end - cursor, None));
            }
            work.push(Work {
                object: &landing.object,
                which,
                at: landing.at + span.start,
                segments,
                algorithm: landing.algorithm,
                stated,
            });
        }
    }

    let found: Vec<Result<(), Failed>> = std::thread::scope(|scope| {
        let width = READERS.min(work.len().max(1));
        let per = work.len().div_ceil(width.max(1));
        let mut reading = Vec::with_capacity(width);
        for lane in 0..width {
            let mine = work
                .get(lane * per..((lane + 1) * per).min(work.len()))
                .unwrap_or(&[]);
            let file = &file;
            let path = &refill.path;
            reading.push(scope.spawn(move || {
                let mut out = Vec::with_capacity(mine.len());
                let mut scratch = Vec::new();
                for item in mine {
                    let mut hasher = Digesting::new(item.algorithm);
                    let mut at = item.at;
                    let mut outcome = Ok(());
                    for (len, dst) in &item.segments {
                        let len = usize::try_from(*len).unwrap_or(0);
                        let bytes: &mut [u8] = match dst {
                            // SAFETY: caller's clause, plus the disjointness
                            // the walk above preserves — no two items alias.
                            Some(dst) => unsafe { core::slice::from_raw_parts_mut(dst.0, len) },
                            None => {
                                scratch.resize(len, 0);
                                &mut scratch[..len]
                            }
                        };
                        if let Err(why) = read_exact_at(file, bytes, at) {
                            outcome = Err(Failed::Read(format!("read at {at}: {why}")));
                            break;
                        }
                        hasher.update(bytes);
                        at += len as u64;
                    }
                    out.push(outcome.and_then(|()| {
                        let found = hasher.finish();
                        match found == item.stated {
                            true => Ok(()),
                            false => Err(Failed::Rotten(item.refusal(path, &found))),
                        }
                    }));
                }
                out
            }));
        }
        reading
            .into_iter()
            .flat_map(|thread| {
                thread.join().unwrap_or_else(|_| {
                    vec![Err(Failed::Read("a read worker panicked".to_string()))]
                })
            })
            .collect()
    });

    let mut rotten = None;
    for outcome in found {
        match outcome {
            Ok(()) => {}
            Err(Failed::Rotten(why)) => {
                rotten.get_or_insert(why);
            }
            Err(Failed::Read(why)) => return Err(why),
        }
    }
    rotten.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use checkpoint::file::emit::{self, Object, Payload};
    use checkpoint::layout::Records;
    use ztensor::{Leaf, Term};

    fn tmp(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cs_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn trace(names: &[&str]) -> Trace {
        Trace {
            facts: Default::default(),
            name: "qwen_3".to_string(),
            platform: poem_ir::Platform::Cuda,
            params: names
                .iter()
                .map(|name| poem_ir::Param {
                    name: (*name).to_string(),
                    shape: vec![4096],
                    shard: poem_ir::Split::Replicated,
                    dtype: poem_ir::Dtype::U8,
                    layout: poem_ir::ParamLayout::default(),
                    placement: poem_ir::ParamPlacement::default(),
                    experts: None,
                    format: None,
                })
                .collect(),
            caches: Vec::new(),
            values: Vec::new(),
            nodes: Vec::new(),
            outputs: Vec::new(),
            drafter: None,
            inputs: Vec::new(),
            covers: Vec::new(),
            cover_hints: Vec::new(),
            banks: Vec::new(),
            drafting: Default::default(),
            whole_tokens: Vec::new(),
            patches: None,
            ragged_axes: Vec::new(),
        }
    }

    fn leaves<'a>(planes: &'a [(&'a str, Vec<u8>)]) -> Vec<Object<'a>> {
        planes
            .iter()
            .map(|(name, data)| Object::leaf(name, vec![data.len() as u64], Leaf::U8, data))
            .collect()
    }

    #[test]
    fn checkpoint_serving_every_case() {
        a_plane_is_found_by_its_name_and_not_by_where_it_sits();
        the_fill_rebuilds_the_image_from_one_object_and_sees_a_changed_byte();
        an_ordinary_checkpoint_is_not_a_serving_artifact();
    }

    fn a_plane_is_found_by_its_name_and_not_by_where_it_sits() {
        let dir = tmp("byname");
        let path = dir.join("m.zt");
        let planes = vec![
            ("head", vec![2u8; 4096]),
            ("norm", vec![3u8; 4096]),
            ("embed", vec![1u8; 4096]),
        ];
        emit::write(
            &path,
            &Records::canonical(),
            &BTreeMap::new(),
            4096,
            &leaves(&planes),
            |o, p, _| panic!("{o}/{p} is not streamed"),
        )
        .unwrap();

        let trace = trace(&["embed", "norm", "head"]);
        let serving = Serving::open(&path, &trace, &ModelContract::default())
            .expect("a serving artifact opens");
        assert_eq!(serving.plane(0), Some(&planes[2].1[..]));
        assert_eq!(serving.plane(1), Some(&planes[1].1[..]));
        assert_eq!(serving.plane(2), Some(&planes[0].1[..]));
        assert_eq!(serving.plane(3), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    fn the_fill_rebuilds_the_image_from_one_object_and_sees_a_changed_byte() {
        let dir = tmp("refill");
        let path = dir.join("m.zt");
        let codes = vec![0x5Au8; 2 * 128 / 2];
        let scales = vec![1u8; 8];
        let biases = vec![2u8; 8];
        emit::write(
            &path,
            &Records::canonical(),
            &BTreeMap::new(),
            4096,
            &[Object {
                name: "w",
                shape: vec![2, 128],
                term: Some(Term::parse("g64_u4_bf16_b_bf16").unwrap()),
                layout: None,
                attributes: None,
                planes: vec![
                    Payload::Whole(&codes),
                    Payload::Whole(&scales),
                    Payload::Whole(&biases),
                ],
            }],
            |o, p, _| panic!("{o}/{p} is not streamed"),
        )
        .unwrap();
        let trace = trace(&["w", "w.scales", "w.biases"]);
        let serving = Serving::open(&path, &trace, &ModelContract::default())
            .expect("a serving artifact opens");
        assert_eq!(serving.plane(1), Some(&scales[..]));
        serving.verify_planes(&[0, 1, 2]).unwrap();

        let layout = vec![(0u64, 0u64, 128u64, 256u64), (2, 256, 8, 64)];
        serving.covers(&layout).unwrap();
        let why = serving.covers(&[(0, 0, 64, 256)]).unwrap_err();
        assert!(why.contains("declares 64"), "{why}");
        let refill = serving.refill(&layout).expect("a described fill");
        assert_eq!(refill.landings.len(), 1);
        assert_eq!(refill.landings[0].planes.len(), 2);

        let mut image = vec![0xAAu8; 320];
        // SAFETY: the landings tile `image`, which is this thread's own.
        unsafe { read_into(&refill, image.as_mut_ptr()) }.expect("the fill reads and verifies");
        assert_eq!(&image[..128], &codes[..]);
        assert!(
            image[128..256].iter().all(|b| *b == 0),
            "the reservation's tail is zeroed"
        );
        assert_eq!(&image[256..264], &biases[..]);

        // The fill holds no view of the artifact. Windows refuses to rewrite
        // a file while a view of it is mapped, so the artifact closes first.
        drop(serving);
        let mut raw = std::fs::read(&path).unwrap();
        let at = raw
            .windows(8)
            .position(|w| w == &scales[..])
            .expect("the scales are in the file");
        raw[at + 3] ^= 0xFF;
        std::fs::write(&path, &raw).unwrap();
        // SAFETY: the same landings over the same `image` as above.
        let why = unsafe { read_into(&refill, image.as_mut_ptr()) }
            .expect_err("a rotted block must not pass");
        assert!(why.contains("block 0 of \"w\""), "{why}");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn an_ordinary_checkpoint_is_not_a_serving_artifact() {
        let dir = tmp("plain");
        let path = dir.join("plain.zt");
        let mut writer = checkpoint::file::write::Writer::create(&path, &BTreeMap::new()).unwrap();
        let decl = checkpoint::types::TensorDecl {
            id: checkpoint::types::TensorId(0),
            name: "embed".to_string(),
            shape: vec![16],
            encoding: checkpoint::types::Encoding::Raw(checkpoint::types::DType::U8),
            alignment: 256,
            visibility: checkpoint::types::Visibility::default(),
        };
        writer.add_tensor(&decl, &[0u8; 16]).unwrap();
        writer.finish().unwrap();
        assert!(Serving::open(&path, &trace(&["embed"]), &ModelContract::default()).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }
}
