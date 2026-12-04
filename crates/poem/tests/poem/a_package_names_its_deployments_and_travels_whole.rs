//! `SPECS` (with per-model `schema(...)` recipes) states a package's models and
//! the serving configs it admits, each named by the one grammar; and its
//! digest follows its files.

use poem::star::{Deploy, Package};

const TOY: &str = r#"
TEMPLATE = template("raw", stop = ["<eos>"])
TOKENIZER = tokenizer(markers = [["<eos>"]], parts = {"vision": [["<image>"]]})

SPECS = [
    spec(
        "toy-1b",
        template = TEMPLATE,
        tokenizer = TOKENIZER,
        parts = ["vision"],
        drafters = ["mtp"],
        vocab = 16,
        hidden = 8,
        schema = [
            schema(weights = dtype.bf16, kv = dtype.bf16),
            schema(weights = [dtype.u4g64, dtype.u2g64], kv = dtype.bf16, parts = ["vision"], drafter = "mtp"),
        ],
    ),
    spec(
        "toy-1b-mini-l2",
        mini = True,
        template = TEMPLATE,
        tokenizer = TOKENIZER,
        vocab = 16,
        hidden = 8,
        schema = [schema(weights = dtype.bf16, kv = dtype.e4m3)],
    ),
]

def model(c, deploy):
    s = struct(
        embed = embed(c.vocab, c.hidden, deploy.weights[0]),
        head = linear(c.hidden, c.vocab, deploy.weights[0]),
    )

    def forward(s, inputs):
        return ops.linear.lm_head(s.embed(inputs.tokens()), s.head)

    return module(s, forward)
"#;

fn toy() -> Package {
    Package::new("toy", &[("toy.poem", TOY)]).unwrap_or_else(|e| panic!("{e:#}"))
}

#[test]
fn a_manifest_lists_its_models_and_deployments_in_order() {
    let package = toy();
    let manifest = package.manifest();
    let ids: Vec<&str> = manifest.models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["toy-1b", "toy-1b-mini-l2"]);
    assert!(manifest.model("toy-1b-mini-l2").unwrap().mini);
    let names: Vec<String> = manifest
        .deployments
        .iter()
        .map(|(id, d)| manifest.model(id).unwrap().name(d))
        .collect();
    assert_eq!(
        names,
        [
            "toy-1b-bf16-kv-bf16",
            "toy-1b-vision-mtp-u4g64-u2g64-kv-bf16",
            "toy-1b-mini-l2-bf16-kv-e4m3",
        ]
    );
}

#[test]
fn a_name_parses_back_to_the_deployment_it_names() {
    let package = toy();
    let manifest = package.manifest();
    for (id, deploy) in &manifest.deployments {
        let model = manifest.model(id).unwrap();
        for tp in [1, 4] {
            let deploy = Deploy {
                tp,
                ..deploy.clone()
            };
            let name = model.name(&deploy);
            let (parsed, back) = manifest.parse(&name).expect(&name);
            assert_eq!(
                (parsed.id.as_str(), &back),
                (id.as_str(), &deploy),
                "{name}"
            );
        }
    }
    // The miniature's id extends the whole model's: the longer id is tried
    // first, so its names are not read as the whole model's.
    assert_eq!(
        manifest.parse("toy-1b-mini-l2-bf16-kv-bf16").unwrap().0.id,
        "toy-1b-mini-l2"
    );
    assert!(manifest.parse("toy-1b-audio-bf16-kv-bf16").is_none());
    assert!(manifest.parse("toy-1b-mini-l2-mtp-bf16-kv-bf16").is_none());
}

#[test]
fn a_manifest_refuses_a_deployment_its_model_cannot_serve() {
    let refused = |package: &str| {
        Package::new("toy", &[("package.poem", package)])
            .err()
            .map(|e| format!("{e:#}"))
            .unwrap_or_else(|| panic!("loaded:\n{package}"))
    };
    let why = refused(
        r#"
TEMPLATE = template("raw", stop = ["<eos>"])
TOKENIZER = tokenizer()
SPECS = [spec("toy-1b", template = TEMPLATE, tokenizer = TOKENIZER, schema = [schema(weights = dtype.bf16, kv = dtype.bf16, drafter = "mtp")])]
"#,
    );
    assert!(why.contains("pairs with no mtp drafter"), "{why}");
    let why = refused(
        r#"
TEMPLATE = template("raw", stop = ["<eos>"])
TOKENIZER = tokenizer()
SPECS = [spec("toy-1b", template = TEMPLATE, tokenizer = TOKENIZER, schema = [schema(weights = dtype.bf16, kv = dtype.bf16, parts = ["vision"])])]
"#,
    );
    assert!(why.contains("vision"), "{why}");
}

#[test]
fn tracing_refuses_a_deployment_outside_the_spec_automatically() {
    let package = toy();
    let base = Deploy {
        weights: vec![poem::Precision::of(poem::Dtype::Bf16)],
        kv: poem::Dtype::Bf16,
        tp: 1,
        ep: 1,
        parts: Vec::new(),
        drafter: None,
        yarn: None,
        tap: None,
        layers: None,
        experts: None,
    };
    let why = package
        .trace(
            "toy-1b-mini-l2",
            &Deploy {
                drafter: Some("mtp".into()),
                ..base.clone()
            },
            "toy-1b-mini-l2-mtp-bf16-kv-bf16",
            poem::Platform::Cuda,
        )
        .unwrap_err()
        .to_string();
    assert!(why.contains("pairs with no mtp drafter"), "{why}");

    let why = package
        .trace(
            "toy-1b-mini-l2",
            &Deploy {
                parts: vec!["vision".into()],
                ..base.clone()
            },
            "toy-1b-mini-l2-vision-bf16-kv-bf16",
            poem::Platform::Cuda,
        )
        .unwrap_err()
        .to_string();
    assert!(why.contains("carries no vision part"), "{why}");

    // The spec that does declare parts/drafters still traces cleanly.
    package
        .trace(
            "toy-1b",
            &Deploy {
                parts: vec!["vision".into()],
                drafter: Some("mtp".into()),
                ..base
            },
            "toy-1b-vision-mtp-bf16-kv-bf16",
            poem::Platform::Cuda,
        )
        .expect("declared part and drafter trace");
}

#[test]
fn a_package_digest_follows_its_files() {
    let package = toy();
    let same = toy();
    assert_eq!(package.digest(), same.digest());
    let edited = Package::new("toy", &[("toy.poem", &format!("{TOY}\n# a comment\n"))]).unwrap();
    assert_ne!(package.digest(), edited.digest());
    assert_eq!(package.files().count(), 1);
}
