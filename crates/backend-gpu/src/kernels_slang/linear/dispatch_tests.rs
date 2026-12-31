//! `Encode`'s contract: `groups` counts workgroups, never tiles times
//! threads. Regression: the register GEMM took its tile from `SV_GroupID`
//! but launched 256 times the tiles it has (a5fe3b70f).

use std::cell::RefCell;
use std::fmt::Debug;

use dtype::Dtype;

use crate::kernels_slang::encode::{ABSENT, ArgValue, Encode, Fire, Target, Tier, asked};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::linear::gemm;
use crate::kernels_slang::linear::qmm::{self, Qmm};
use crate::kernels_slang::tensor::{Bank, Tensor};

/// A sink that fires nothing and keeps every fire.
struct Recorder(RefCell<Vec<Fire>>);

impl Encode for Recorder {
    fn fire(&self, fire: Fire, _args: &[ArgValue]) -> Result<(), Error> {
        self.0.borrow_mut().push(fire);
        Ok(())
    }

    fn absent(&self) -> Result<ArgValue, Error> {
        Ok(ArgValue::Buffer(ABSENT, None))
    }

    fn target(&self) -> Target {
        Target::Spirv
    }
}

#[test]
fn the_register_gemm_launches_a_workgroup_a_tile() {
    // (rows, columns, contraction, columns a tile): the 64- and 32-column
    // forms; either tile lands 256 rows.
    for (m, n, k, cols) in [(2048, 1024, 1024, 64), (2048, 96, 64, 32)] {
        let rec = Recorder(RefCell::new(Vec::new()));
        let t = |buf, rows, width| Tensor::new(buf, rows, width, Dtype::Bf16);
        let tactic = gemm::Tactic {
            tier: Tier::Baseline,
            vector: 0,
            wide: true,
        };
        let act = t(0, m, k);
        gemm::matmul(
            &rec,
            tactic,
            act,
            t(1, n, k),
            t(2, m, n),
            crate::kernels_slang::ssm::RowSpan::whole(act),
        )
        .unwrap();
        let fires = rec.0.take();
        assert_eq!(fires.len(), 1);
        let fire = &fires[0];
        assert!(fire.entrypoint.starts_with("linear_gemm_register_"));
        assert_eq!(
            fire.groups,
            [n.div_ceil(cols), m.div_ceil(256), 1],
            "{m} x {n} x {k}: `{}`",
            fire.entrypoint
        );
    }
}

/// The chooser states every row count its kernel changes at: a batch takes
/// the kernel of the last count asked at or before it, so a load names each a
/// batch it holds takes, on the dense product and the quantized.
#[test]
fn a_product_states_every_row_count_its_kernel_turns_at() {
    const OP: &str = "linear.matmul";
    const CAPACITY: u32 = 2304;
    const K: u32 = 1024;
    // `kernel` at each row count to the capacity against its answer at the
    // last of `counts` before it.
    let holds = |counts: Vec<u32>, kernel: &dyn Fn(u32) -> Option<Fire>, what: &dyn Debug| {
        let key = |m| kernel(m).map(|fire| (fire.entrypoint, fire.tier));
        let mut asked = None;
        for m in 1..=CAPACITY {
            if counts.contains(&m) {
                asked = Some(key(m));
            }
            assert_eq!(asked, Some(key(m)), "{m} rows: {what:?}");
        }
    };

    for target in [Target::Spirv, Target::Wgsl] {
        for tier in Tier::ALL {
            for vector in [0].into_iter().chain(gemm::VECTOR_ROWS) {
                for wide in [false, true] {
                    let tactic = gemm::Tactic { tier, vector, wide };
                    // (the last is the Qwen 3 rerankers' head, whose square
                    // is more words than WGSL's grid counts)
                    for n in [48, 96, 1024, 4096, 151_669] {
                        holds(
                            asked(&gemm::turns(target, tactic, n, K), CAPACITY),
                            &|m| Some(gemm::kernel(target, tactic, OP, m, n, K).unwrap()),
                            &(target, tactic, n),
                        );
                        gemm::kernels(target, tactic, OP, n, K, u32::MAX).unwrap();
                    }
                }
            }
        }
    }

    let tiled = [1, 64, 256].map(|crossover_tg| Qmm::Tiled { crossover_tg });
    let register = [(32, false), (32, true), (64, false), (64, true)]
        .map(|(bm, k16)| Qmm::RegisterTiled { bm, k16 });
    let vector = [1, 2, 4, 8].map(|vecs| Qmm::Qmv { vecs });
    let spirv = [Qmm::Coopmat].into_iter().chain(register);
    let both = tiled.into_iter().chain(vector);
    let rungs = spirv
        .map(|rung| (Target::Spirv, rung))
        .chain(both.flat_map(|rung| [(Target::Spirv, rung), (Target::Wgsl, rung)]));
    for (target, rung) in rungs {
        for n in [1024, 4096] {
            for bits in [4, 8] {
                // A capacity that pads to no whole tile of the largest, too.
                for capacity in [CAPACITY, CAPACITY - 40] {
                    let bounds = |m| {
                        let codes = Tensor::new(1, n, K, Dtype::Bf16);
                        qmm::Bounds {
                            act: Tensor::new(0, m, K, Dtype::Bf16),
                            w: Bank {
                                codes,
                                scales: codes,
                                biases: Some(codes),
                                group: 64,
                                bits,
                            },
                            biases: codes,
                            y: Tensor::new(2, m, n, Dtype::Bf16),
                            m,
                            n,
                            k: K,
                            group: 64,
                            bits,
                        }
                    };
                    holds(
                        asked(&qmm::turns(target, rung, &bounds(1), capacity), capacity),
                        &|m| {
                            let m = m.min(capacity);
                            qmm::kernel(target, OP, rung, &bounds(m), capacity).unwrap()
                        },
                        &(target, rung, n, bits, capacity),
                    );
                }
            }
        }
    }
}
