//! Routed experts whose biases are added a token at a time, over their
//! route's weights: the weight cache streams such a bias inside each expert's
//! atom with its banks, and it is read there.

use std::collections::BTreeMap;

use backend_cpu::Forward;
use backend_cpu::forward::{Output, Values};
use poem::Dtype;
use poem_compiler::catalog::Deployment;

use crate::backend::{self, DeviceBoot, Lane, Seated};
use crate::coded::{bf16, mxfp4};
use crate::model_logits::{CONTEXT, Fixture, PAGE, cut_to, fixture_in, load_on, seeded_bf16, word};

/// Two layers of sunk attention and four of eight biased experts a token.
const ARGS: &str = "size=20b,layers=2,experts=8,hidden=256,inter=256,vocab=512,q_heads=4,\
                    kv_heads=2,window=32";

/// The banks stored as MXFP4 codes, one token through four of them answers
/// the CPU engine's logits over the values the codes hold.
#[test]
fn routed_experts_with_biases_answer_the_oracle() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let program = cut_to("gpt_oss", ARGS);
    let plain = fixture_in(Some(&program), "gpt-oss-biased", None, "").trace;

    let path = std::env::temp_dir().join(format!(
        "pie-{}-routed-biases-{}.zt",
        backend::NAME,
        std::process::id()
    ));
    let mut writer = ztensor::Writer::create(&path).expect("the file opens");
    let mut stored: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut params: Vec<_> = plain.params.iter().collect();
    params.sort_by(|a, b| a.name.cmp(&b.name));
    for param in params {
        // (a routed bank is an expert's matrix an expert)
        let (dtype, (planes, values)) = if param.shape.len() == 3 {
            (Dtype::Mxfp4, mxfp4(&param.shape))
        } else {
            assert_eq!(param.dtype, Dtype::Bf16, "`{}`", param.name);
            let count = param.shape.iter().product::<u64>() as usize;
            // A routed bias as large as what it is added to.
            let gain = if param.name.ends_with("_bias") {
                16.0
            } else {
                1.0
            };
            let values: Vec<f32> = (seeded_bf16(&param.name, count).iter())
                .map(|value| value * gain)
                .collect();
            (Dtype::Bf16, (bf16(&values), values))
        };
        let term = ztensor::Term::parse(dtype.term()).expect("its format is a type");
        writer
            .object(param.name.as_str(), |o| {
                o.shape(param.shape.clone())
                    .term(term)
                    .planes(planes.iter().map(Vec::as_slice))
            })
            .unwrap_or_else(|why| panic!("`{}` lands: {why}", param.name));
        stored.insert(param.name.clone(), values);
    }
    writer.finish().expect("the file closes");
    assert!(plain.params.iter().any(|param| param.shape.len() == 3));

    let platform = backend::PLATFORM;
    let src = ztensor::Source::open(&path).expect("the artifact opens");
    let formats = checkpoint::file::formats::artifact_formats(&src).expect("its formats");
    let served = Deployment::of_canonical(
        program,
        "gpt-oss-biased",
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
    let fixture = Fixture {
        trace: (served.try_trace(platform)).unwrap_or_else(|why| panic!("tracing: {}", why.0)),
        contract: (served.contract(&src, platform)).unwrap_or_else(|why| panic!("reading: {why}")),
        container: path.clone(),
    };
    assert!(
        (fixture.trace.params.iter()).any(|param| param.dtype == Dtype::Mxfp4),
        "the banks are served in their codes"
    );

    // (its rates say nothing here)
    let device = DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    let mut shell = load_on(
        &fixture,
        PAGE,
        CONTEXT,
        &device,
        engine::load::Residency::default(),
        engine::runahead::Runahead::F1,
    )
    .expect("a device is bound");
    let tokens = [11u32];
    shell.open(0).expect("the slot opens");
    let got = shell
        .fire_seated(&[Seated {
            held: Some(0),
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, 1),
                tokens: &tokens,
            })
        }])
        .expect("the fire lands");
    let got = got.last().expect("a row is read out");
    let outs = Forward::new(plain.clone(), None, &|name, _| stored[name].clone())
        .expect("the oracle loads")
        .at_context(CONTEXT, PAGE)
        .step(&tokens, 0, word(&plain, 1))
        .expect("the oracle steps");
    drop(shell);
    let _ = std::fs::remove_file(&path);
    let want = (outs.iter())
        .find_map(|out| match out {
            Output {
                name,
                values: Values::F32(values),
                ..
            } if name == "logits" => Some(&values[values.len() - got.len()..]),
            _ => None,
        })
        .expect("the oracle reads out logits");
    let size = want.iter().fold(0f32, |most, v| most.max(v.abs()));
    let off = got.iter().zip(want).map(|(got, want)| {
        assert!(got.is_finite() && want.is_finite(), "{got} against {want}");
        (got - want).abs()
    });
    let off = off.fold(0f32, f32::max) / size;
    eprintln!("1 token(s): {off:.4} of the largest logit apart");
    assert!(
        off <= 0.03,
        "the logits stand {off} of the largest apart from the oracle's"
    );
}

/// A kernel handed a weight the host streams, or a window of it, is refused
/// by the weight's name: its handle holds none of the weight's bytes.
#[test]
fn a_streamed_weight_read_as_a_plane_is_refused_by_name() {
    use backend_gpu::kernels_slang::{Tensor, gather::embed::embed_weighted};
    let Some(mut gpu) = crate::gpu::Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const WIDTH: u32 = 8;
    let ids = Tensor::new(gpu.up_i32(&[1, 0]), 1, 2, Dtype::I32);
    let weights = Tensor::new(gpu.up_f32(&[0.5, 0.5]), 1, 2, Dtype::F32);
    let y = Tensor::new(gpu.zeros(WIDTH as usize), 1, WIDTH, Dtype::Bf16);
    let whole = gpu.named("layers.0.mlp.down_bias");
    let window = gpu.window(whole, 0, 2 * WIDTH as usize);
    for table in [whole, window] {
        let table = Tensor::new(table, 2, WIDTH, Dtype::Bf16);
        let refused = gpu
            .fires(|c| {
                embed_weighted(
                    c,
                    ids,
                    weights,
                    table,
                    2,
                    y,
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(y),
                )
            })
            .expect_err("the table is no plane");
        let refused = refused.to_string();
        assert!(
            refused.contains("weight `layers.0.mlp.down_bias`, which is streamed from the host"),
            "{refused}"
        );
    }
}

/// A route's weighted biases added to a row answer the reference where the
/// bank is held whole and where it is read through the expert table, an
/// expert in the pool's slots or staged; a route of no expert adds none.
#[test]
fn a_bias_held_whole_and_one_streamed_answer_the_reference() {
    use backend_gpu::kernels_slang::linear::moe::combine::{bias_sum, bias_sum_tabled};
    use backend_gpu::kernels_slang::linear::moe::select::ExpertTable;
    use backend_gpu::kernels_slang::{Segments, Tensor};

    use crate::gpu::{Gpu, close, noise};

    const EXPERTS: usize = 3;
    const TOP: usize = 2;
    const ROWS: usize = 5;
    const WIDTH: usize = 40;
    /// The words of an expert's atom before its bias.
    const BEFORE: usize = 6;
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let ids: [i32; ROWS * TOP] = [0, 1, 2, 0, 1, 2, 2, -1, 1, 0];
    let shares: Vec<f32> = (0..ROWS * TOP).map(|i| 0.1 + 0.08 * i as f32).collect();
    let (x, xr) = gpu.up(&noise(51, ROWS * WIDTH));
    let (whole, bias) = gpu.up(&noise(52, EXPERTS * WIDTH));
    let want: Vec<f64> = (0..ROWS * WIDTH)
        .map(|i| {
            let (row, column) = (i / WIDTH, i % WIDTH);
            let added = (row * TOP..(row + 1) * TOP).map(|route| {
                usize::try_from(ids[route]).map_or(0.0, |expert| {
                    f64::from(shares[route]) * f64::from(bias[expert * WIDTH + column])
                })
            });
            f64::from(xr[i]) + added.sum::<f64>()
        })
        .collect();
    let xt = t(x, ROWS, WIDTH, Dtype::Bf16);
    let routes = t(gpu.up_i32(&ids), ROWS, TOP, Dtype::I32);
    let weights = t(gpu.up_f32(&shares), ROWS, TOP, Dtype::F32);

    // Experts 2 and 0 in the pool's slots, 1 staged.
    let atom = |expert: usize| -> Vec<u32> {
        let own = &bias[expert * WIDTH..][..WIDTH];
        std::iter::repeat_n(0x7fc0_7fc0, BEFORE)
            .chain((own.as_chunks::<2>().0.iter()).map(|p| p[0].to_bits() >> 16 | p[1].to_bits()))
            .collect()
    };
    let pool = [atom(2), atom(0)].concat();
    let stage = atom(1);
    let words = stage.len() as u32;
    let table = ExpertTable {
        units: t(gpu.up_u32(&[1, u32::MAX, 0]), EXPERTS, 1, Dtype::U32),
        staged: t(gpu.up_u32(&[u32::MAX, 0, u32::MAX]), EXPERTS, 1, Dtype::U32),
        stage: t(gpu.up_u32(&stage), stage.len(), 1, Dtype::U32),
        hits: t(gpu.up_u32(&[0; EXPERTS]), EXPERTS, 1, Dtype::U32),
        pool: Segments::one(gpu.up_u32(&pool), 2 * words),
        unit_words: words,
        atom_words: words,
        atom_first: 0,
        origins: [0, 0, 0, BEFORE as u32],
        count: false,
    };
    let bank = t(whole, EXPERTS, WIDTH, Dtype::Bf16);
    for streamed in [false, true] {
        let landed = gpu.zeros(ROWS * WIDTH);
        let y = t(landed, ROWS, WIDTH, Dtype::Bf16);
        // The first row in a window of its own, the others behind it.
        for (row0, rows) in [(0, 1), (1, ROWS - 1)] {
            let [x, routes, weights, y] = [xt, routes, weights, y].map(|of| Tensor {
                rows: rows as u32,
                ..of
            });
            gpu.run(|c| {
                if streamed {
                    bias_sum_tabled(c, x, &table, routes, weights, y, row0)
                } else {
                    bias_sum(c, x, bank, routes, weights, y, row0)
                }
            });
        }
        close(
            &gpu.down(landed, ROWS * WIDTH),
            &want,
            &format!("biases streamed {streamed}"),
        );
    }
}
