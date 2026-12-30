//! Tables past what one binding holds: hashed n-gram tables gathered side by
//! side (`gather.embed` of several ids a token), and a token table and an
//! output head stored in codes.

use std::collections::BTreeMap;
use std::path::Path;

use backend_cpu::Forward;
use backend_cpu::forward::{Output, Values};
use backend_gpu::serve::CheckRungs;
use poem::Dtype;
use poem::star::{Program, Source};
use poem_compiler::Budget;
use poem_compiler::catalog::Deployment;
use poem_ir::Trace;

use crate::backend::{self, Boot, DeviceBoot, Lane, Seated, Shell};
use crate::coded::bf16;
use crate::model_logits::{CONTEXT, Fixture, PAGE, fixture_deployed, word};

/// Memories of eight heads each, over tables of their own.
const MODEL: &str = r#"
def memory(at, head):
    heads = [head + 2 * i for i in range(8)]
    offsets = [head * i + i * (i - 1) for i in range(8)]
    rows = head * 8 + 56
    s = struct(table = embed(rows, 64), ids = state([2], dtype.i32))
    mults = [6364136223846793005 + 2 * at, 1442695040888963407, 4906718216340321 + 4 * at]
    def forward(s, ids):
        grams = ops.gather.ngram_ids(ids, s.ids, 255, mults, heads, offsets, 4, None)
        return ops.gather.embed_concat(grams, s.table, rows)
    return module(s, forward)

def forward(s, inputs):
    ids = inputs.tokens()
    y = s.first(ids)
    if s.second != None:
        y = y + s.second(ids)
    if s.taps != None:
        y = ops.ssm.causal_conv1d_dilated(y, s.taps, s.kept, 4, 3)
    output("logits", y.read())

def model(tables = 1, conv = 0, head = 40009):
    s = struct(
        first = memory(0, head),
        second = memory(1, head) if tables == 2 else None,
        taps = weight([512, 4]) if conv else None,
        kept = state([3 * 3 + 1, 512]) if conv else None,
    )
    return program(s, forward)
"#;

/// The rows of a table whose first head hashes to `head`.
const fn rows(head: usize) -> usize {
    8 * head + 56
}
const ROWS: usize = rows(40009);
const WIDTH: usize = 64;
/// Under what either form of a table takes: its codes 10 MiB.
const BINDING: u64 = 8 << 20;

/// `program`, called with `args`, over the artifact at `path`.
fn served(path: &Path, program: &str, args: &[&str]) -> Fixture {
    let source = Source::files([("memories.poem", program.to_string())]).expect("the file is held");
    let args = poem::Args::parse(args.iter().copied()).expect("the arguments parse");
    let program = Program::open_with_args(&source, "memories.poem", &args)
        .unwrap_or_else(|why| panic!("{why:#}"));
    let src = ztensor::Source::open(path).expect("the artifact opens");
    let formats = checkpoint::file::formats::artifact_formats(&src).expect("its formats");
    let platform = backend::PLATFORM;
    let served = Deployment::of_canonical(
        program,
        "memories",
        &src,
        &formats,
        None,
        None,
        1,
        1,
        platform,
        &[],
    )
    .unwrap_or_else(|why| panic!("deploying: {}", why.0));
    Fixture {
        trace: (served.try_trace(platform)).unwrap_or_else(|why| panic!("tracing: {}", why.0)),
        contract: (served.contract(&src, platform)).unwrap_or_else(|why| panic!("reading: {why}")),
        container: path.to_path_buf(),
    }
}

/// Table `at`'s planes of `rows` rows at `dtype`, a row's values its own, and
/// the values.
fn table(at: usize, dtype: Dtype, rows: usize) -> (Vec<Vec<u8>>, Vec<f32>) {
    let code = |i: usize| (i * 7 + i / WIDTH * 5 + i / (16 * WIDTH) * 3 + at) % 16;
    let scale = |row: usize| f32::powi(2.0, -((row / 256 % 4) as i32));
    let bias = |row: usize| (row / 1024 % 32) as f32 * scale(row);
    let values = (0..rows * WIDTH)
        .map(|i| code(i) as f32 * scale(i / WIDTH) + bias(i / WIDTH))
        .collect::<Vec<_>>();
    if dtype == Dtype::Bf16 {
        return (bf16(&values), values);
    }
    let codes: Vec<u8> = match dtype {
        Dtype::U8g64 => (0..rows * WIDTH).map(|i| code(i) as u8).collect(),
        _ => (0..rows * WIDTH / 2)
            .map(|b| (code(2 * b) | code(2 * b + 1) << 4) as u8)
            .collect(),
    };
    let each = |of: &dyn Fn(usize) -> f32| bf16(&(0..rows).map(of).collect::<Vec<_>>()).remove(0);
    (vec![codes, each(&scale), each(&bias)], values)
}

/// The artifact at `path`, its first `tables` tables stored at `dtype`, and
/// their values.
fn write(path: &Path, dtype: Dtype, tables: usize) -> BTreeMap<String, Vec<f32>> {
    write_beside(path, dtype, tables, ROWS, &[])
}

/// [`write`] of `rows` rows a table, the convolution's taps beside the tables
/// where given: a row of four a channel.
fn write_beside(
    path: &Path,
    dtype: Dtype,
    tables: usize,
    rows: usize,
    taps: &[f32],
) -> BTreeMap<String, Vec<f32>> {
    let mut writer = ztensor::Writer::create(path).expect("the file opens");
    let term = ztensor::Term::parse(dtype.term()).expect("its format is a type");
    let mut stored = BTreeMap::new();
    for (at, name) in ["first.table", "second.table"][..tables].iter().enumerate() {
        let (planes, values) = table(at, dtype, rows);
        writer
            .object(*name, |o| {
                o.shape(vec![rows as u64, WIDTH as u64])
                    .term(term.clone())
                    .planes(planes.iter().map(Vec::as_slice))
            })
            .unwrap_or_else(|why| panic!("`{name}` lands: {why}"));
        stored.insert(name.to_string(), values);
    }
    if !taps.is_empty() {
        let shape = [taps.len() as u64 / 4, 4];
        writer
            .add("taps", shape, ztensor::Leaf::BF16, &bf16(taps).remove(0))
            .expect("the taps land");
        stored.insert("taps".to_string(), taps.to_vec());
    }
    writer.finish().expect("the file closes");
    stored
}

/// `fixture` loaded where one binding holds `most` bytes, its fires laid to
/// the rung of `rows`.
fn loaded(fixture: &Fixture, most: Option<u64>, rows: u32) -> backend_gpu::error::Result<Shell> {
    let device = DeviceBoot {
        max_buffer: most,
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    Shell::load(Boot {
        trace: fixture.trace.clone(),
        contract: &fixture.contract,
        checkpoint: &fixture.container,
        budget: Budget::new(2, 16),
        patches: None,
        voxels: None,
        profile: None,
        page_size: PAGE,
        context: CONTEXT,
        declared: None,
        slots: 2,
        runahead: engine::runahead::Runahead::F1,
        device: &device,
        residency: engine::load::Residency {
            device: crate::gpu::share(),
            ..engine::load::Residency::default()
        },
        handed: None,
        check: Some(CheckRungs::To(rows)),
        places_programs: false,
    })
}

/// A lane's prompt, then decodes of one token: fires of one shape whose ids
/// differ.
const FIRES: [&[u32]; 5] = [&[3, 141, 59, 26, 53, 58, 97], &[93], &[23], &[84], &[62]];

/// `shell`'s logits of `fires` are the CPU engine's.
fn answers_the_oracle(
    shell: &mut Shell,
    trace: &Trace,
    stored: &BTreeMap<String, Vec<f32>>,
    fires: &[&[u32]],
) {
    shell.open(0).expect("the slot opens");
    let mut oracle = Forward::new(trace.clone(), None, &|name, _| stored[name].clone())
        .expect("the oracle loads")
        .at_context(CONTEXT, PAGE);
    let mut held = 0;
    for &tokens in fires {
        let rows = tokens.len() as u32;
        let word = word(trace, rows);
        let got = shell
            .fire_seated(&[Seated {
                held: Some(held),
                ..Seated::of(Lane {
                    slot: 0,
                    word,
                    tokens,
                })
            }])
            .expect("the fire lands");
        let got = got.last().expect("a row is read out");
        let outs = oracle.step(tokens, held, word).expect("the oracle steps");
        let want = (outs.iter())
            .find_map(|out| match out {
                Output {
                    name,
                    values: Values::F32(values),
                    ..
                } if name == "logits" => Some(&values[values.len() - got.len()..]),
                _ => None,
            })
            .expect("the oracle reads out its row");
        let wrong = got.iter().zip(want).filter(|(got, want)| got != want);
        assert_eq!(
            wrong.count(),
            0,
            "{rows} rows after {held}, of {} values",
            got.len()
        );
        assert!(want.iter().any(|v| *v != 0.0));
        held += rows;
    }
}

/// A table past one binding stays on the host, and answers the oracle over
/// fires of one shape whose ids differ.
#[test]
fn a_hashed_table_past_one_binding_answers_the_oracle_from_the_host() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    // (of two tables, each fire's second gather lays rows over the first's)
    for (dtype, tables) in [(Dtype::U4g64, 1), (Dtype::U8g64, 2), (Dtype::Bf16, 1)] {
        let path = std::env::temp_dir().join(format!(
            "pie-{}-side-by-side-{dtype}-{}.zt",
            backend::NAME,
            std::process::id()
        ));
        let stored = write(&path, dtype, tables);
        let fixture = served(&path, MODEL, &[&format!("tables={tables}")]);
        let mut shell =
            loaded(&fixture, Some(BINDING), 16).unwrap_or_else(|why| panic!("{dtype}: {why}"));
        assert!(shell.weights_stream(), "{dtype}: a table is on the host");
        answers_the_oracle(&mut shell, &fixture.trace, &stored, &FIRES);
        drop(shell);
        let _ = std::fs::remove_file(&path);
    }
}

/// An n-gram memory behind a convolution of its rows three apart, both over
/// states a lane carries from fire to fire, answers the CPU engine however its
/// rows are fired: as prompts, a row at a time after one, and as steps that
/// keep their rows buffered and fold them later, whose kernels are their own.
#[test]
fn an_ngram_layer_answers_the_oracle_however_its_rows_are_fired() {
    use engine::fire::{FoldLen, Lineage, RsVerb};
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "pie-{}-ngram-layer-{}.zt",
        backend::NAME,
        std::process::id()
    ));
    let taps: Vec<f32> = (0..512 * 4)
        .map(|i| ((i * 29 + i / 4 * 7) % 17) as f32 / 16.0 - 0.5)
        .collect();
    let stored = write_beside(&path, Dtype::U4g64, 1, rows(1009), &taps);
    let fixture = served(&path, MODEL, &["conv=1", "head=1009"]);
    let mut shell = loaded(&fixture, None, 16).unwrap_or_else(|why| panic!("{why}"));
    // As many rows as a seat keeps buffered here, an end of sequence among
    // them, which cuts the ids hashed together.
    let all = 32u32;
    let tokens: Vec<u32> = (0..all)
        .map(|at| if at == 21 { 255 } else { (at * 37 + 11) % 250 })
        .collect();
    let mut oracle = Forward::new(fixture.trace.clone(), None, &|name, _| stored[name].clone())
        .expect("the oracle loads")
        .at_context(CONTEXT, PAGE);
    let one = word(&fixture.trace, 1);
    let want: Vec<Vec<f32>> = (0u32..)
        .zip(&tokens)
        .map(|(at, &token)| {
            let outs = oracle.step(&[token], at, one).expect("the oracle steps");
            match outs.into_iter().find(|out| out.name == "logits") {
                Some(Output {
                    values: Values::F32(row),
                    ..
                }) => row,
                _ => panic!("the oracle reads out its row"),
            }
        })
        .collect();
    let per_page = shell.pools().rs_rows().expect("an rs list").tokens.max(1);
    let buffered = |held: u32, rows: u32, folded: u32, fold: u32| RsVerb::Buffer {
        pages: vec![0; (held + rows).div_ceil(per_page) as usize],
        base: 0,
        folded,
        fold: FoldLen::Host(fold),
        lineage: Lineage::Set,
    };
    // Fires of `rows` rows from `from` on, `keep` buffered at the most: each
    // folds those past it, once its own are in.
    let kept = |from: u32, rows: u32, keep: u32| {
        let mut folded = from;
        (from..all).step_by(rows as usize).map(move |held| {
            let rows = rows.min(all - held);
            let fold = (held - folded).saturating_sub(keep);
            folded += fold;
            (rows, Some((folded - fold, fold)))
        })
    };
    let folds = |rows: &[u32]| rows.iter().map(|&n| (n, None)).collect::<Vec<_>>();
    let steps = |first: &[u32]| {
        let mut rows = first.to_vec();
        let left = all - first.iter().sum::<u32>();
        rows.extend(std::iter::repeat_n(1, left as usize));
        folds(&rows)
    };
    let ways = [
        ("prompts", folds(&[16, 12, 4])),
        ("steps after one row", steps(&[1])),
        ("steps after a prompt", steps(&[16, 4])),
        // (one row buffered: the ids before it are the window's a fold rolled)
        (
            "steps that fold the row before",
            folds(&[16]).into_iter().chain(kept(16, 1, 0)).collect(),
        ),
        (
            "steps that buffer",
            folds(&[16]).into_iter().chain(kept(16, 1, 5)).collect(),
        ),
        (
            "windows that buffer",
            folds(&[16]).into_iter().chain(kept(16, 3, 4)).collect(),
        ),
    ];
    for (way, fires) in ways {
        shell.open(0).expect("the slot opens");
        let mut held = 0;
        for (rows, buffer) in fires {
            let rs = match buffer {
                Some((folded, fold)) => buffered(held, rows, folded, fold),
                None => RsVerb::Fold,
            };
            let got = shell
                .fire_seated(&[Seated {
                    held: Some(held),
                    rs: &rs,
                    ..Seated::of(Lane {
                        slot: 0,
                        word: word(&fixture.trace, rows),
                        tokens: &tokens[held as usize..][..rows as usize],
                    })
                }])
                .unwrap_or_else(|why| panic!("{way}, {rows} rows after {held}: {why}"));
            held += rows;
            let (got, want) = (got.last().expect("a row"), &want[held as usize - 1]);
            let most = want.iter().fold(0f32, |most, v| most.max(v.abs()));
            assert_eq!(got.len(), want.len());
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(got, want)| (got - want).abs() <= 0.01 * most),
                "{way}: row {} is not the oracle's",
                held - 1
            );
        }
        assert_eq!(held, all);
    }
    let _ = std::fs::remove_file(&path);
}

/// A token table and a matrix of the same rows: an output head, or a layer's.
const HEADED: &str = r#"
def model(of_a_head = 1):
    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        y = ops.linear.lm_head(x, s.head) if of_a_head else s.head(x)
        output("logits", y.read())
    return program(struct(embed = embed(8192, 4096), head = linear(4096, 8192)), forward)
"#;

/// A load of a recurrence whose top rung is one row, under a page of the rows
/// it buffers, comes up and answers: its own walks replay no more rows than it
/// lays.
#[test]
fn a_recurrence_of_one_row_a_fire_loads_and_answers() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "pie-{}-one-row-{}.zt",
        backend::NAME,
        std::process::id()
    ));
    let stored = write(&path, Dtype::U4g64, 1);
    let fixture = served(&path, MODEL, &[]);
    let mut shell = loaded(&fixture, None, 1).unwrap_or_else(|why| panic!("{why}"));
    answers_the_oracle(&mut shell, &fixture.trace, &stored, &FIRES[1..]);
    let _ = std::fs::remove_file(&path);
}

/// The rows and columns of [`HEADED`]'s planes.
const SHAPE: [usize; 2] = [8192, 4096];

/// The artifact of [`HEADED`] at `path`, both planes in codes of `bits` bits.
fn write_coded(path: &Path, dtype: Dtype, bits: usize) {
    let mut writer = ztensor::Writer::create(path).expect("the file opens");
    let term = ztensor::Term::parse(dtype.term()).expect("its format is a type");
    let [rows, width] = SHAPE;
    for (at, name) in ["embed", "head"].into_iter().enumerate() {
        let codes: Vec<u8> = (0..rows * width * bits / 8)
            .map(|i| (i * 37 + i / width * 11 + at * 5) as u8)
            .collect();
        let groups = rows * width / 64;
        let scale: Vec<f32> = (0..groups)
            .map(|g| f32::powi(2.0, -8 - (g % 3) as i32))
            .collect();
        let bias: Vec<f32> = scale.iter().map(|scale| scale * -8.0).collect();
        let planes = [codes, bf16(&scale).remove(0), bf16(&bias).remove(0)];
        writer
            .object(name, |o| {
                o.shape(SHAPE.map(|n| n as u64).to_vec())
                    .term(term.clone())
                    .planes(planes.iter().map(Vec::as_slice))
            })
            .unwrap_or_else(|why| panic!("`{name}` lands: {why}"));
    }
    writer.finish().expect("the file closes");
}

/// A token table and an output head in codes, each cut into pieces, answer
/// the bits they answer whole: their readers read every piece.
#[test]
fn a_coded_table_and_head_past_one_binding_answer_as_whole() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    for (dtype, bits) in [(Dtype::U4g64, 4), (Dtype::U8g64, 8)] {
        let path = std::env::temp_dir().join(format!(
            "pie-{}-coded-head-{dtype}-{}.zt",
            backend::NAME,
            std::process::id()
        ));
        write_coded(&path, dtype, bits);
        let fixture = served(&path, HEADED, &["of_a_head=1"]);
        // (a lane's last row reads the table's first piece, the other's its last)
        let tokens = [[8191, 5], [0, 8190]];
        let [whole, cut] = [None, Some(BINDING)].map(|most| {
            let mut shell =
                loaded(&fixture, most, 16).unwrap_or_else(|why| panic!("{dtype}: {why}"));
            let lanes = [0, 1].map(|slot| {
                shell.open(slot).expect("the slot opens");
                Seated {
                    held: Some(0),
                    ..Seated::of(Lane {
                        slot,
                        word: word(&fixture.trace, 2),
                        tokens: &tokens[slot as usize],
                    })
                }
            });
            let got = shell.fire_seated(&lanes).expect("the fire lands");
            let asked = shell.asked_kernels();
            let in_pieces = asked
                .iter()
                .any(|kernel| kernel.starts_with("gather_rows_place_"));
            assert_eq!(in_pieces, most.is_some(), "{dtype}: {asked:?}");
            got
        });
        assert!(whole.iter().flatten().any(|v| *v != 0.0));
        assert!(whole.iter().flatten().all(|v| v.is_finite()));
        assert!(
            whole == cut,
            "{dtype}: the cut planes' bits are the whole ones'"
        );
        let _ = std::fs::remove_file(&path);
    }
}

/// A plane past one binding that an op reads whole is refused, by its name
/// and the op's.
#[test]
fn a_plane_read_whole_past_one_binding_is_refused_by_name() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "pie-{}-read-whole-{}.zt",
        backend::NAME,
        std::process::id()
    ));
    write_coded(&path, Dtype::U8g64, 8);
    let fixture = served(&path, HEADED, &["of_a_head=0"]);
    loaded(&fixture, None, 16).expect("one binding holds each plane");
    let refused = match loaded(&fixture, Some(BINDING), 16) {
        Ok(_) => panic!("a plane read in part is served"),
        Err(why) => why.to_string(),
    };
    let _ = std::fs::remove_file(&path);
    assert!(
        refused.contains("`head`") && refused.contains("`linear.matmul` reads it whole"),
        "{refused}"
    );
}

/// Two layers of gated delta attention, the second behind a memory of sixteen
/// heads over a table of 960,000 rows of 64 columns.
const MEMORIZING: &str = "qwen4(size=35b_a3b,layers=2,hidden=1024,vocab=512,eos=511,experts=8,\
                          inter=128,shared_inter=128,ple_base_vocab=60000,ple_divisible_by=64)";

/// Each fire's last row of [`FIRES`], one lane decoding.
fn read_out(shell: &mut Shell, trace: &Trace) -> Vec<Vec<f32>> {
    shell.open(0).expect("the slot opens");
    let mut held = 0;
    FIRES
        .map(|tokens| {
            let got = shell
                .fire_seated(&[Seated {
                    held: Some(held),
                    ..Seated::of(Lane {
                        slot: 0,
                        word: word(trace, tokens.len() as u32),
                        tokens,
                    })
                }])
                .expect("the fire lands");
            held += tokens.len() as u32;
            got.last().expect("a row is read out").clone()
        })
        .to_vec()
}

/// A model whose hashed table stays on the host answers what it does with
/// the table on the device, bit for bit, in each form the table is stored.
#[test]
fn a_model_with_its_hashed_table_on_the_host_answers_as_on_the_device() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    // (a binding every other plane of the model lies in, and the table does not)
    for dtype in [Dtype::Bf16, Dtype::U4g64, Dtype::U8g64] {
        let deploy = poem_compiler::catalog::one_rank(dtype, Dtype::Bf16);
        let fixture = fixture_deployed(None, MEMORIZING, &deploy, &format!("-{dtype}"));
        let [device, host] = [None, Some(3 * BINDING)].map(|most| {
            let mut shell =
                loaded(&fixture, most, 16).unwrap_or_else(|why| panic!("{dtype}: {why}"));
            assert_eq!(shell.weights_stream(), most.is_some(), "{dtype}");
            read_out(&mut shell, &fixture.trace)
        });
        assert!(device.iter().flatten().all(|v| v.is_finite()));
        assert!(device[1] != device[2], "the decodes answer apart");
        assert!(device == host, "{dtype}: the host's rows are the device's");
    }
}
