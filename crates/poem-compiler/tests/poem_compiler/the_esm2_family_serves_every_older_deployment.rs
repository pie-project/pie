//! The ESM-2 family's closure: every older deployment of the `esm2` package
//! is served by the program of its size, gated weight by weight (`gate`) and
//! imported to its one dtype (`gate_by_target`) over a fixture of its
//! release (f32, as each ships), and served as stored (`gate_as_stored`, its
//! bf16 deployments) over the release re-saved at bf16 and over the
//! release's own f32, whose wide tensors a load reads over.
//!
//! One intended divergence: every ESM-2 release states `token_dropout`, which
//! zeroes a `<mask>`'s embedding and rescales each lane's rows by its masked
//! share (`drop_masked`); the older package reads the table and no more. Each
//! entry states that model fact (`FIDELITY`), and the older deployments are
//! gated against the entries with it taken out; that it alone sets the two
//! apart is shown by gating the committed entries, which fails.

use crate::equivalence::altered::altered_models;
use crate::equivalence::encoders::{Protein, esm2_checkpoint, esm2_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, within};

const T33_650M: Protein = Protein {
    vocab: 33,
    hidden: 1280,
    layers: 33,
    inter: 5120,
};

const T30_150M: Protein = Protein {
    vocab: 33,
    hidden: 640,
    layers: 30,
    inter: 2560,
};

const T12_35M: Protein = Protein {
    vocab: 33,
    hidden: 480,
    layers: 12,
    inter: 1920,
};

const T36_3B: Protein = Protein {
    vocab: 33,
    hidden: 2560,
    layers: 36,
    inter: 10240,
};

const MINI: Protein = Protein {
    vocab: 33,
    hidden: 256,
    layers: 2,
    inter: 512,
};

const SIZES: [(&str, &str, Protein); 5] = [
    ("esm2-t33-650m", "esm2_t33_650m.poem", T33_650M),
    ("esm2-t30-150m", "esm2_t30_150m.poem", T30_150M),
    ("esm2-t12-35m", "esm2_t12_35m.poem", T12_35M),
    ("esm2-t36-3b", "esm2_t36_3b.poem", T36_3B),
    ("esm2-mini", "esm2_mini.poem", MINI),
];

/// The model facts the program reads and the older package does not, by the
/// text an entry states each at: ESM-2's `token_dropout`.
const FIDELITY: [(&str, &str); 1] = [("token_dropout = True", "token_dropout = False")];

/// A models directory whose ESM-2 entries state none of [`FIDELITY`]: what
/// the older package serves.
fn older() -> Scratch {
    let entries: Vec<&str> = SIZES.iter().map(|(_, entry, _)| *entry).collect();
    let edits: Vec<(&str, &str, &str)> = (entries.iter())
        .flat_map(|&entry| FIDELITY.map(|(is, was)| (entry, is, was)))
        .collect();
    altered_models(&entries, &edits)
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let older = older();
    within(older.path(), every_older_deployment_gated);
}

/// Each of [`FIDELITY`] alone sets the program apart from an older
/// deployment: its graph, not its lanes' count, differs.
#[test]
fn each_intended_divergence_is_one() {
    for (fact, _) in FIDELITY {
        let why = gate("esm2-mini-bf16-kv-bf16", "esm2_mini.poem", None, None).expect_err(fact);
        assert!(
            why.contains("esm2_mini.poem")
                && why.contains("differs")
                && !why.contains("does not open")
                && !why.contains("does not trace"),
            "{fact}: {why}"
        );
    }
}

fn every_older_deployment_gated() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for (id, entry, c) in SIZES {
        let dir = Scratch::new("esm2");
        let src = esm2_checkpoint(dir.path(), &c, "F32");
        let bf16_dir = Scratch::new("esm2-bf16");
        let bf16 = esm2_checkpoint(bf16_dir.path(), &c, "BF16");
        let mut served = 0;
        for d in poem_compiler::catalog::repository()
            .deployments()
            .filter(|d| d.origin_name() == "esm2" && d.model.id == id)
        {
            let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract && alike.media.is_empty(), "{alike:?}");
            weighed += 1;
            if d.deploy.weights.len() == 1 {
                gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
                targeted += 1;
            }
            if d.deploy
                .weights
                .iter()
                .all(|w| w.dtype == poem::Dtype::Bf16)
            {
                gate_as_stored(&d.name, entry, &bf16, None).unwrap_or_else(|e| panic!("{e}"));
                // The release's own f32, served as stored, is this bf16
                // deployment too: a weight stored wider than the deployment
                // computes is read over to it at load, as a weight stating
                // its own dtype is.
                gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
                stored += 1;
            }
            served += 1;
        }
        assert!(served > 0, "`{id}`: the catalog serves no deployment of it");
    }
    let all = poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.origin_name() == "esm2")
        .count();
    assert_eq!(weighed, all);
    assert_eq!((weighed, targeted, stored), (8, 8, 5));
}

#[test]
fn a_program_of_another_width_is_caught() {
    let why = gate(
        "esm2-t30-150m-bf16-kv-bf16",
        "esm2_t12_35m.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_one_width_off_is_caught_by_its_tensor() {
    let older = older();
    let dir = Scratch::new("esm2-wide");
    let name = "esm.encoder.layer.4.intermediate.dense.weight";
    let src = esm2_checkpoint_with(dir.path(), &T12_35M, "F32", |tensors| {
        let t = tensors.iter_mut().find(|t| t.0 == name).unwrap();
        t.1 = vec![1921, 480];
    });
    let why = within(older.path(), || {
        gate(
            "esm2-t12-35m-bf16-kv-bf16",
            "esm2_t12_35m.poem",
            Some(&src),
            None,
        )
    })
    .unwrap_err();
    // The contract catches it at the leaf the tensor feeds.
    assert!(
        why.contains("'layers.4.fc1.w'") && why.contains("declares shape"),
        "{why}"
    );
}

#[test]
fn a_bf16_checkpoint_served_as_stored_by_an_8_bit_deployment_is_caught() {
    let older = older();
    let dir = Scratch::new("esm2-stored-otherwise");
    let src = esm2_checkpoint(dir.path(), &T30_150M, "BF16");
    within(older.path(), || {
        gate_as_stored(
            "esm2-t30-150m-u8g64-kv-bf16",
            "esm2_t30_150m.poem",
            &src,
            None,
        )
    })
    .unwrap_err();
}
