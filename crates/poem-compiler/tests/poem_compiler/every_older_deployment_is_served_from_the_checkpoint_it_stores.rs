//! The serving switch's comparison: each of the `qwen35` package's older
//! deployments against the program of its size served from the checkpoint
//! that stores exactly it (`Deployment::of_program`, as `[model] spec`
//! serves one). That checkpoint holds the parts and drafter the deployment
//! names, at the precisions it states: Transformers' bf16, mlx-community's
//! 4-bit codes, Qwen's block FP8, ModelOpt's mix (each sparse: a header
//! over a hole). Served so, a program deploys what the older deployment
//! does, traces as it does, reads the checkpoint as its contract does and
//! stamps its artifact by its entry and digest, not the package's.
//!
//! A program served as stored computes over what its checkpoint stores as
//! its model states (`model(..., acts = ...)`, group by group): Qwen's
//! block FP8 against e4m3 activations in 1x128 blocks (`a8`), ModelOpt's
//! routed NVFP4 experts against NVFP4 (`nvfp4a4`). One checkpoint is
//! computed over one way: the older deployments reading ModelOpt's experts
//! against bf16 are the package's knob. No release stores 8-bit affine
//! codes.

use std::collections::{BTreeMap, BTreeSet};

use poem::star::{Program, Source, same_lanes};
use poem_compiler::catalog::{Deployment, repository};
use poem_ir::Platform;

use crate::equivalence::{
    Dflash, Layout, Qwen35, Readout, Scratch, contract_difference, models, qwen35_checkpoint,
};
use crate::the_qwen35_family_serves_every_older_deployment::MOVED;

/// A value of a spec's Starlark repr.
#[derive(Clone, Debug)]
enum V {
    Num(f64),
    Str(String),
    Bool(bool),
    None,
    List(Vec<V>),
    Fields(Vec<(String, V)>),
}

impl V {
    fn get(&self, key: &str) -> &V {
        let V::Fields(fields) = self else {
            panic!("`{key}` of a value with no fields: {self:?}")
        };
        fields
            .iter()
            .find(|(k, _)| k == key)
            .map_or_else(|| panic!("no `{key}` in {self:?}"), |(_, v)| v)
    }

    fn n(&self, key: &str) -> u64 {
        match self.get(key) {
            V::Num(n) => *n as u64,
            other => panic!("`{key}` is {other:?}, not a number"),
        }
    }

    fn truth(&self, key: &str) -> bool {
        matches!(self.get(key), V::Bool(true))
    }

    fn len(&self, key: &str) -> u64 {
        match self.get(key) {
            V::List(items) => items.len() as u64,
            other => panic!("`{key}` is {other:?}, not a list"),
        }
    }
}

/// Parses the repr a frozen spec prints: `struct(k=v, ...)`, lists, dicts
/// of strings, numbers, strings, `True`, `False` and `None`.
struct Parser<'a>(&'a [u8], usize);

impl Parser<'_> {
    fn skip(&mut self) {
        while self.1 < self.0.len() && self.0[self.1].is_ascii_whitespace() {
            self.1 += 1;
        }
    }

    fn eat(&mut self, c: u8) -> bool {
        self.skip();
        let at = self.0.get(self.1) == Some(&c);
        if at {
            self.1 += 1;
        }
        at
    }

    fn word(&mut self) -> String {
        self.skip();
        let start = self.1;
        while self.1 < self.0.len()
            && (self.0[self.1].is_ascii_alphanumeric() || b"_.+-".contains(&self.0[self.1]))
        {
            self.1 += 1;
        }
        String::from_utf8(self.0[start..self.1].to_vec()).unwrap()
    }

    fn string(&mut self) -> String {
        assert!(self.eat(b'"'));
        let start = self.1;
        while self.0[self.1] != b'"' {
            self.1 += 1;
        }
        self.1 += 1;
        String::from_utf8(self.0[start..self.1 - 1].to_vec()).unwrap()
    }

    fn value(&mut self) -> V {
        self.skip();
        match self.0[self.1] {
            b'"' => V::Str(self.string()),
            b'[' => {
                self.1 += 1;
                let mut items = Vec::new();
                while !self.eat(b']') {
                    items.push(self.value());
                    self.eat(b',');
                }
                V::List(items)
            }
            b'{' => {
                self.1 += 1;
                let mut fields = Vec::new();
                while !self.eat(b'}') {
                    let key = self.string();
                    assert!(self.eat(b':'));
                    fields.push((key, self.value()));
                    self.eat(b',');
                }
                V::Fields(fields)
            }
            _ => match self.word().as_str() {
                "True" => V::Bool(true),
                "False" => V::Bool(false),
                "None" => V::None,
                "struct" => {
                    assert!(self.eat(b'('));
                    let mut fields = Vec::new();
                    while !self.eat(b')') {
                        let key = self.word();
                        assert!(self.eat(b'='), "`{key}` names no value");
                        fields.push((key, self.value()));
                        self.eat(b',');
                    }
                    V::Fields(fields)
                }
                number => V::Num(
                    number
                        .parse()
                        .unwrap_or_else(|_| panic!("{number:?} is no value")),
                ),
            },
        }
    }
}

/// A size's dimensions, as its older spec states them, and its block
/// drafters by name.
fn dimensions(d: &Deployment) -> (Qwen35, BTreeMap<String, Dflash>) {
    let text = d
        .model
        .spec_config
        .as_ref()
        .expect("an older model states its spec")
        .value()
        .to_string();
    let c = Parser(text.as_bytes(), 0).value();
    let routed = c
        .truth("routed")
        .then(|| (c.n("experts"), c.n("shared_inter")));
    let vision = match c.get("vision") {
        V::None => None,
        v => Some((v.n("depth"), v.n("hidden"), v.n("inter"))),
    };
    let V::Fields(heads) = c.get("dflash") else {
        panic!("`dflash` is no dict")
    };
    let heads = heads
        .iter()
        .map(|(name, h)| {
            let conv = match h.get("conv") {
                V::None => None,
                v => Some((v.n("taps"), v.n("group"))),
            };
            let readout = match h.get("readout") {
                V::None => None,
                v => {
                    let kind = match v.get("kind") {
                        V::Str(k) if k == "selector" => Readout::Selector,
                        V::Str(k) if k == "markov" => Readout::Markov,
                        other => panic!("`{name}` reads out by {other:?}"),
                    };
                    Some((kind, v.n("rank")))
                }
            };
            let head = Dflash {
                taps: h.len("taps"),
                blocks: h.len("windows"),
                q_heads: h.n("q_heads"),
                kv_heads: h.n("kv_heads"),
                head_dim: h.n("head_dim"),
                inter: h.n("inter"),
                conv,
                readout,
            };
            (name.clone(), head)
        })
        .collect();
    let dims = Qwen35 {
        vocab: c.n("vocab"),
        hidden: c.n("hidden"),
        layers: c.n("layers"),
        attn_every: c.n("attn_every"),
        q_heads: c.n("q_heads"),
        kv_heads: c.n("kv_heads"),
        head_dim: c.n("head_dim"),
        k_heads: c.n("k_heads"),
        v_heads: c.n("v_heads"),
        k_dim: c.n("k_dim"),
        v_dim: c.n("v_dim"),
        conv_kernel: c.n("conv_kernel"),
        inter: c.n("inter"),
        tied: c.truth("tied"),
        vision,
        mtp: false,
        eagle: false,
        routed,
        dflash: None,
    };
    (dims, heads)
}

/// How a release stores the precisions `d` states, if one does.
fn layout_of(d: &Deployment, next: bool) -> Option<Layout> {
    use poem::Dtype::{Bf16, E4m3tile128, Nvfp4, U4g64};
    let dtypes: BTreeSet<String> = d
        .deploy
        .weights
        .iter()
        .map(|p| format!("{:?}", p.dtype))
        .collect();
    let of = |ds: &[poem::Dtype]| ds.iter().map(|d| format!("{d:?}")).collect::<BTreeSet<_>>();
    Some(if dtypes == of(&[Bf16]) {
        if next { Layout::Next } else { Layout::Hf }
    } else if dtypes == of(&[U4g64]) {
        if next {
            Layout::NextMlxU4
        } else {
            Layout::MlxU4
        }
    } else if dtypes == of(&[E4m3tile128]) {
        if next { Layout::NextFp8 } else { Layout::HfFp8 }
    } else if dtypes == of(&[Bf16, Nvfp4, E4m3tile128]) && !next {
        Layout::ModelOpt
    } else {
        return None;
    })
}

/// The older deployments computing over a checkpoint otherwise than its
/// release was calibrated for: ModelOpt's NVFP4 experts against bf16
/// activations, an older package's recipe, where the release ships the
/// `input_scale` its W4A4 reads (as the `nvfp4a4` deployments of the same
/// checkpoint compute). The package's knob, not a release's, so no
/// program serves them as stored.
const KNOBBED: [&str; 4] = [
    "qwen36-35b-a3b-bf16-nvfp4-e4m3tile128a8-kv-e4m3",
    "qwen36-35b-a3b-bf16-nvfp4-e4m3tile128a8-kv-bf16",
    "qwen36-35b-a3b-mini-bf16-nvfp4-e4m3tile128a8-kv-e4m3",
    "qwen36-35b-a3b-mini-bf16-nvfp4-e4m3tile128a8-kv-bf16",
];

/// What `d` and the program `entry` served from the checkpoint storing `d`
/// differ in, if they do.
fn served(d: &Deployment, entry: &str) -> Result<Deployment, String> {
    let (mut c, heads) = dimensions(d);
    if !d.deploy.parts.iter().any(|p| p == "vision") {
        c.vision = None;
    }
    match d.deploy.drafter.as_deref() {
        None => {}
        Some("mtp") => c.mtp = true,
        Some("eagle") => c.eagle = true,
        Some(head) => {
            c.dflash = Some(
                *heads
                    .get(head)
                    .ok_or_else(|| format!("`{}`: its spec states no `{head}`", d.name))?,
            );
        }
    }
    let next = entry.starts_with("qwen3_next");
    let layout = layout_of(d, next).ok_or_else(|| format!("`{}`: no release stores it", d.name))?;
    let dir = Scratch::new(&format!("stored-{}", d.name));
    let src = qwen35_checkpoint(dir.path(), &c, layout);
    let program = Program::open(&Source::dir(models()), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    let stem = entry.trim_end_matches(".poem");
    let new = Deployment::of_program(
        program,
        stem,
        &src,
        // No drafter asked for: the head the checkpoint ships, else itself.
        None,
        Some(d.deploy.kv),
        1,
        1,
    )
    .map_err(|e| {
        format!(
            "`{}`: `{entry}` serves no deployment of it: {}",
            d.name, e.0
        )
    })?;
    let why = |what: &str| format!("`{}` against `{entry}` served as stored: {what}", d.name);

    // It deploys what the older deployment does: its parts, drafter and
    // kv. Its weights name each precision the checkpoint stores (a router's
    // 8-bit codes beside 4-bit ones), which the older deployment's one
    // dtype leaves to its package; the trace and contract compare them.
    let parts = |d: &Deployment| d.deploy.parts.iter().cloned().collect::<BTreeSet<_>>();
    if (parts(d), &d.deploy.drafter, d.deploy.kv)
        != (parts(&new), &new.deploy.drafter, new.deploy.kv)
    {
        return Err(why(&format!(
            "parts {:?}, drafter {:?}, kv {:?}; not {:?}, {:?}, {:?}",
            parts(&new),
            new.deploy.drafter,
            new.deploy.kv,
            parts(d),
            d.deploy.drafter,
            d.deploy.kv
        )));
    }
    if (new.model.layers, new.model.vocab) != (d.model.layers, d.model.vocab) {
        return Err(why(&format!(
            "{} layers over {} ids, not {} over {}",
            new.model.layers, new.model.vocab, d.model.layers, d.model.vocab
        )));
    }

    // It traces as the older deployment does, under the older name.
    let platform = Platform::Cuda;
    let old = d
        .recorded(platform)
        .map_err(|e| why(&format!("the older does not trace: {}", e.0)))?;
    let s = new.program().expect("served by a program");
    let is = s
        .program
        .trace(&d.name, platform, &s.knobs)
        .map_err(|e| why(&format!("does not trace: {e:#}")))?;
    same_lanes(&old, &is).map_err(|e| why(&e.to_string()))?;
    if let Some(how) = poem_ir::canon::difference(&old, &is) {
        return Err(why(&format!("the graphs differ: {how}")));
    }

    // It reads the checkpoint as the older deployment's contract does.
    let was = d
        .contract(&src, platform)
        .map_err(|e| why(&format!("the older does not read the checkpoint: {e}")))?;
    let reads = new
        .contract(&src, platform)
        .map_err(|e| why(&format!("does not read the checkpoint: {e}")))?;
    if let Some(how) = contract_difference(&was, &reads) {
        return Err(why(&format!("reads otherwise: {how}")));
    }
    Ok(new)
}

/// The older deployments an import makes of what a release stores
/// otherwise, which no program serves as stored: a block drafter's head
/// quantized to the trunk's 4-bit codes (its maker ships it bf16, and its
/// taps' fused `fc` is read apart, which MLX's packing does not split); an
/// MTP head so quantized (mlx-community's releases drop it); and Qwen3-Next
/// at 4-bit codes (its reader reads no MLX codes).
const IMPORTED: [&str; 10] = [
    "qwen36-27b-mtp-u4g64-kv-bf16",
    "qwen36-27b-dflash-u4g64-kv-bf16",
    "qwen38-27b-dflash2-u4g64-kv-bf16",
    "qwen38-27b-dspark-u4g64-kv-bf16",
    "qwen38-27b-mtp-u4g64-kv-bf16",
    "qwen35-d9b-dflash-u4g64-kv-bf16",
    "qwen36-35b-a3b-dflash-u4g64-kv-bf16",
    "qwen36-35b-a3b-dflash2-u4g64-kv-bf16",
    "qwen36-35b-a3b-mtp-u4g64-kv-bf16",
    "qwen3-next-80b-a3b-u4g64-kv-bf16",
];

#[test]
#[ignore = "builds and reads each of the 99 deployments' release-size checkpoints"]
fn every_release_size_deployment_is_served_from_the_checkpoint_it_stores() {
    let moved: BTreeMap<&str, &str> = MOVED.into_iter().collect();
    let imported: BTreeSet<&str> = IMPORTED.into_iter().chain(KNOBBED).collect();
    let mut stamps: BTreeMap<String, BTreeSet<(String, String)>> = BTreeMap::new();
    let (mut alike, mut unstored) = (Vec::new(), Vec::new());
    let mut differ = Vec::new();
    for d in repository()
        .deployments()
        .filter(|d| d.origin_name() == "qwen35")
    {
        let entry = moved[d.model.id.as_str()];
        if layout_of(d, entry.starts_with("qwen3_next")).is_none() {
            unstored.push(d.name.clone());
            continue;
        }
        match (served(d, entry), imported.contains(d.name.as_str())) {
            (Ok(new), false) => {
                // An artifact is stamped by the entry and its digest; the
                // older one by the package and its.
                assert_eq!(new.origin_name(), entry);
                assert_ne!(new.digest(), d.digest(), "{}", d.name);
                assert_eq!(new.name, entry.trim_end_matches(".poem"));
                stamps
                    .entry(entry.to_string())
                    .or_default()
                    .insert((new.origin_name().to_string(), new.digest()));
                alike.push(d.name.clone());
            }
            (Err(_), true) => {}
            (Ok(_), true) => differ.push(format!("`{}` is served as stored after all", d.name)),
            (Err(why), false) => differ.push(why),
        }
    }
    assert!(differ.is_empty(), "{}", differ.join("\n"));
    // One stamp an entry, and none two entries share.
    for (entry, stamped) in &stamps {
        assert_eq!(stamped.len(), 1, "`{entry}` stamps {stamped:?}");
    }
    let digests: BTreeSet<&String> = stamps.values().flatten().map(|(_, d)| d).collect();
    assert_eq!(digests.len(), stamps.len());
    // Of the 99: 8-bit codes no release stores, beside those an import
    // makes and those the package's knob quantizes.
    assert_eq!(unstored, ["qwen35-d0.8b-vision-u8g64-kv-bf16"]);
    assert_eq!(
        (alike.len(), unstored.len(), IMPORTED.len(), KNOBBED.len()),
        (84, 1, 10, 4),
        "alike {alike:?}"
    );
}
