use profile::{Common, Fit, Key, Observation, Platform, Profile, Provenance, SCHEMA, Scope};
use std::time::Duration;
use target::{Architecture, Revision, Target, cpu};

fn id(name: &str) -> Revision {
    Revision {
        name: name.into(),
        revision: "1".into(),
    }
}

fn key() -> Key {
    Key {
        scope: Scope::Kernel,
        signature: "gemm/row".into(),
        implementation: id("gemm"),
        method: id("bench"),
    }
}

fn observation() -> Observation {
    Observation {
        key: key(),
        repetitions: 7.try_into().unwrap(),
        median: Duration::from_micros(40),
        spread: Duration::from_micros(2),
        build_time: None,
        observed_peak_bytes: Some(64),
    }
}

fn snapshot() -> Profile {
    Profile {
        target: Target {
            driver: None,
            toolchain: None,
            libraries: vec![],
            installed: vec![],
            architecture: Architecture::Cpu(cpu::Target::X86_64 {
                avx2: true,
                fma: true,
                avx512f: false,
                avx512bf16: false,
            }),
        },
        provenance: Provenance {
            schema: SCHEMA,
            revision: id("snapshot"),
            source: "offline".into(),
            machine: id("test-board"),
        },
        platform: Platform::Cpu {
            vector_widths: vec![],
        },
        common: Common {
            observations: vec![observation()],
            ..Default::default()
        },
    }
}

#[test]
fn a_measurement_cannot_cross_target_layout_method_or_revision() {
    let p = snapshot();
    let mut other = p.target.clone();
    if let Architecture::Cpu(cpu::Target::X86_64 { fma, .. }) = &mut other.architecture {
        *fma = false;
    }
    assert!(p.lookup(&p.target, &key()).is_some());
    assert!(p.lookup(&other, &key()).is_none());
    for stale in [
        Key {
            signature: "gemm/col".into(),
            ..key()
        },
        Key {
            method: id("changed"),
            ..key()
        },
        Key {
            implementation: Revision {
                revision: "2".into(),
                ..id("gemm")
            },
            ..key()
        },
        Key {
            scope: Scope::Comparison {
                context: id("decode"),
                baseline: id("old"),
            },
            ..key()
        },
    ] {
        assert!(p.lookup(&p.target, &stale).is_none());
    }
}

#[test]
fn no_match_for_duplicate_stale_or_wrong_platform_data() {
    let mut p = snapshot();
    p.common.observations.push(observation());
    assert!(p.lookup(&p.target, &key()).is_none());
    p.common.observations.pop();
    p.provenance.schema += 1;
    assert!(p.lookup(&p.target, &key()).is_none());
    p.provenance.schema = SCHEMA;
    p.platform = Platform::Cuda {
        gemm_routes: vec![],
    };
    assert!(p.lookup(&p.target, &key()).is_none());
}

#[test]
fn a_fitted_choice_is_specific_to_its_objective() {
    let fit = Fit {
        key: key(),
        objective: id("latency"),
        value: 32,
    };
    assert_eq!(fit.matching(&key(), &id("latency")), Some(&32));
    assert_eq!(fit.matching(&key(), &id("throughput")), None);
}
