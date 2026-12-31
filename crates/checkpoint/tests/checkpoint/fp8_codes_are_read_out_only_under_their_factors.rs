//! FP8 codes are read out under the factors stored beside them, where a cast
//! reads the plane, however the contract then lays its values out, or where
//! the contract scales what it cast. A tensor that would hold their bare
//! values, their factors named by nothing, is refused by its name and the
//! codes'. A plane stored beside no factor
//! (plain float8, as a file cast from bf16 holds) is its bare values, whatever
//! the release's others are.

use checkpoint::contract::{Expr, ModelContract, TensorContract, TensorType};
use checkpoint::executor::Execution;
use checkpoint::executor::sink::MemorySink;
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{CONVERT_TILE_MAP_MASK, StorageTarget, compile_streaming};
use checkpoint::types::{Axis, DType, Encoding, QuantScheme, QuantSpec};

const SIDE: i64 = 256;
const CODES: &str = "w.weight";
const FACTORS: &str = "w.weight_scale_inv";
const BF16: Encoding = Encoding::Raw(DType::Bf16);
const E4M3: Encoding = Encoding::Raw(DType::E4m3);

/// A release of one FP8 plane, its codes all one, so that a value read out is
/// the factor it was read under; one scale for the whole of another; a third
/// with none, its rows one and two in turn; and a fourth scaled by a name no
/// reader knows.
fn release(dir: &std::path::Path) {
    let mut writer =
        crate::release::Release::create(dir.join("model.safetensors")).expect("the release opens");
    let side = SIDE as u64;
    let ones = vec![0x38u8; (SIDE * SIDE) as usize];
    let rows: Vec<u8> = (0..SIDE * SIDE)
        .map(|at| [0x38, 0x40][(at / SIDE % 2) as usize])
        .collect();
    let factors: Vec<u8> = (1..=4u8).flat_map(|f| f32::from(f).to_le_bytes()).collect();
    // An exponent a 32-square block, each two to its place in the grid.
    let steps: Vec<u8> = (0..32).map(|at| 119 + (at % 16) as u8).collect();
    let gains = 5f32.to_le_bytes().repeat(4);
    for (name, shape, leaf, bytes) in [
        (CODES, vec![side, side], ztensor::Leaf::E4M3, &ones[..]),
        (FACTORS, vec![2, 2], ztensor::Leaf::F32, &factors[..]),
        (
            "one.weight",
            vec![side, side],
            ztensor::Leaf::E4M3,
            &ones[..],
        ),
        (
            "one.scale",
            vec![1, 1],
            ztensor::Leaf::F32,
            &3f32.to_le_bytes(),
        ),
        (
            "plain.weight",
            vec![side, side],
            ztensor::Leaf::E4M3,
            &rows[..],
        ),
        (
            "plain.bias",
            vec![side],
            ztensor::Leaf::F32,
            &[0u8; 4 * SIDE as usize][..],
        ),
        (
            "odd.weight",
            vec![side, side],
            ztensor::Leaf::E4M3,
            &ones[..],
        ),
        (
            "odd.scale_weight",
            vec![1],
            ztensor::Leaf::F32,
            &3f32.to_le_bytes(),
        ),
        (
            "mtp.0.h_proj.weight",
            vec![side / 2, side],
            ztensor::Leaf::E4M3,
            &ones[..ones.len() / 2],
        ),
        (
            "mtp.0.h_proj.scale",
            vec![side / 64, side / 32],
            ztensor::Leaf::E8M0,
            &steps[..],
        ),
        (
            "packed.weight",
            vec![side, side / 2],
            ztensor::Leaf::U8,
            &ones[..ones.len() / 2],
        ),
        (
            "packed.weight_scale",
            vec![side, side / 16],
            ztensor::Leaf::E4M3,
            &ones[..ones.len() / 16],
        ),
        ("gain", vec![2, 2], ztensor::Leaf::F32, &gains[..]),
    ] {
        writer.add(name, shape, leaf, bytes).expect("it lands");
    }
    writer.finish().expect("the release is written");
}

/// The factor code `(row, column)` of the plane lies under.
fn factor(row: i64, column: i64) -> f32 {
    (1 + row / 128 * 2 + column / 128) as f32
}

/// `w` of `expr`, `[rows, columns]`, after the tensors `before` it reads.
fn read(
    dir: &std::path::Path,
    before: Vec<TensorContract>,
    expr: Expr,
    shape: [i64; 2],
    named: bool,
) -> Result<Vec<f32>, String> {
    let named: &[(&str, &str)] = if named { &[(CODES, FACTORS)] } else { &[] };
    read_under(dir, before, expr, shape, named)
}

/// [`read`], the contract naming the factors of the planes `named`.
fn read_under(
    dir: &std::path::Path,
    before: Vec<TensorContract>,
    expr: Expr,
    shape: [i64; 2],
    named: &[(&str, &str)],
) -> Result<Vec<f32>, String> {
    let to = match &expr {
        Expr::Cast { to, .. } => to.clone(),
        _ => BF16,
    };
    let mut tensors = before;
    tensors.push(TensorContract::new("w", expr, shape.to_vec(), to));
    let contract = ModelContract {
        alignment: 256,
        tensors,
        groups: Vec::new(),
        factors: (named.iter())
            .map(|(codes, factors)| (codes.to_string(), factors.to_string()))
            .collect(),
    };
    let metadata = parse_metadata(dir).expect("the checkpoint reads");
    let target = StorageTarget {
        tile_map_mask: CONVERT_TILE_MAP_MASK,
        ..StorageTarget::default()
    };
    let plan = compile_streaming(&metadata, &contract, target).map_err(|why| why.to_string())?;
    let mut sink = MemorySink::default();
    (Execution::new(&plan, dir).streaming().sink(&mut sink).run())
        .map_err(|why| why.to_string())?;
    let (_, bytes) = (sink.tensors.iter())
        .find(|(name, _)| name.as_str() == "w")
        .expect("it lands");
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|le| half::bf16::from_le_bytes(*le).to_f32())
        .collect())
}

#[test]
fn a_run_of_a_plane_is_read_under_its_factors() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    release(dir.path());
    let codes = || Expr::src(CODES);
    let bank = TensorType::new(vec![1, SIDE, SIDE], E4M3);
    let flat = |expr: Expr| TensorContract::new("flat", expr, vec![1, SIDE, SIDE], BF16).internal();
    let under = |rows: i64, columns: i64| {
        (rows..SIDE)
            .flat_map(|row| (columns..SIDE).map(move |column| factor(row, column)))
            .collect::<Vec<f32>>()
    };
    for (what, before, expr, at) in [
        ("the plane", vec![], codes().cast(BF16), [0, 0]),
        (
            "rows of it",
            vec![],
            codes().slice(0, 100, 156).cast(BF16),
            [100, 0],
        ),
        (
            "columns of it",
            vec![],
            codes().slice(1, 100, 156).cast(BF16),
            [0, 100],
        ),
        (
            "it as a bank of one, then its rows",
            vec![flat(codes().transmute(bank).cast(BF16))],
            Expr::out("flat")
                .transmute(TensorType::new(vec![SIDE, SIDE], BF16))
                .slice(0, 100, 156),
            [100, 0],
        ),
    ] {
        let shape = [SIDE - at[0], SIDE - at[1]];
        let got = read(dir.path(), before, expr, shape, true);
        assert_eq!(got.as_ref(), Ok(&under(at[0], at[1])), "{what}");
    }

    let halves = Expr::concat(
        0,
        vec![codes().slice(0, 128, 128), codes().slice(0, 0, 128)],
    );
    let got = read(dir.path(), vec![], halves.cast(BF16), [SIDE, SIDE], true);
    let mut swapped = under(128, 0);
    swapped.extend(under(0, 0).into_iter().take((128 * SIDE) as usize));
    assert_eq!(got, Ok(swapped), "its halves joined");

    // One scale over a whole plane is the contract's own to apply.
    let wide = TensorContract::new(
        "wide",
        Expr::src("one.weight").cast(BF16),
        vec![SIDE, SIDE],
        BF16,
    );
    let scale = TensorContract::new("scale", Expr::src("one.scale").cast(BF16), vec![1, 1], BF16);
    let scaled = Expr::out("wide").scale_per_block(Expr::out("scale"));
    let before = vec![wide.internal(), scale.internal()];
    let got = read(dir.path(), before, scaled, [SIDE, SIDE], true);
    assert_eq!(got, Ok(vec![3.0; (SIDE * SIDE) as usize]));
}

/// A release scales the planes it scales and may keep others plain: one of
/// float8 with no factor beside it lands as it is, laid out as it may be.
#[test]
fn a_plane_stored_beside_no_factor_is_its_bare_values() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    release(dir.path());
    let codes = || Expr::src("plain.weight");
    let turned: Vec<i64> = (0..SIDE).map(|row| row * 101 % SIDE).collect();
    let of = |rows: &[i64]| {
        (rows.iter())
            .flat_map(|row| vec![[1.0, 2.0][(row % 2) as usize]; SIDE as usize])
            .collect::<Vec<f32>>()
    };
    let every: Vec<i64> = (0..SIDE).collect();
    for (what, expr, want) in [
        ("whole", codes().cast(BF16), of(&every)),
        (
            "gathered",
            codes().gather(0, turned.clone()).cast(BF16),
            of(&turned),
        ),
    ] {
        let got = read(dir.path(), vec![], expr, [SIDE, SIDE], true);
        assert_eq!(got.map(|got| got == want), Ok(true), "{what}");
    }
}

/// Codes laid out otherwise than as they are stored take their factors along:
/// the plane is read out under them, and its values are laid as the codes
/// were to be.
#[test]
fn codes_laid_out_anew_take_their_factors_along() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    release(dir.path());
    let codes = || Expr::src(CODES);
    let swapped = || (128..SIDE).chain(0..128).collect::<Vec<i64>>();
    let odd = || (0..SIDE).map(|at| at * 101 % SIDE).collect::<Vec<i64>>();
    let of = |rows: Vec<i64>, columns: Vec<i64>| {
        (rows.iter())
            .flat_map(|row| columns.iter().map(move |column| factor(*row, *column)))
            .collect::<Vec<f32>>()
    };
    let all = || (0..SIDE).collect::<Vec<i64>>();
    let over = |expr: Expr| TensorContract::new("over", expr, vec![SIDE, SIDE], E4M3).internal();
    let bank = TensorType::new(vec![2, 128, SIDE], E4M3);
    for (what, before, expr, want) in [
        (
            "rows gathered",
            vec![],
            codes().gather(0, swapped()).cast(BF16),
            of(swapped(), all()),
        ),
        (
            "rows in no order",
            vec![],
            codes().gather(0, odd()).cast(BF16),
            of(odd(), all()),
        ),
        (
            "columns gathered",
            vec![],
            codes().gather(1, odd()).cast(BF16),
            of(all(), odd()),
        ),
        (
            "every other row",
            vec![],
            codes().stride(0, 0, 128, 2).cast(BF16),
            of((0..SIDE).step_by(2).collect(), all()),
        ),
        (
            "codes gathered into a tensor of their own",
            vec![over(codes().gather(0, odd()))],
            Expr::out("over").cast(BF16),
            of(odd(), all()),
        ),
        (
            "gathered runs joined",
            vec![],
            Expr::concat(
                0,
                vec![
                    codes().slice(0, 100, 156),
                    codes().gather(0, odd()).slice(0, 0, 100),
                ],
            )
            .cast(BF16),
            of(
                (100..SIDE).chain(odd().into_iter().take(100)).collect(),
                all(),
            ),
        ),
        (
            "a bank's halves gathered",
            vec![],
            codes()
                .transmute(bank)
                .gather(0, vec![1, 0])
                .transmute(TensorType::new(vec![SIDE, SIDE], E4M3))
                .cast(BF16),
            of(swapped(), all()),
        ),
    ] {
        let shape = [want.len() as i64 / SIDE, SIDE];
        let got = read(dir.path(), before, expr, shape, true);
        assert_eq!(got.map(|got| got == want), Ok(true), "{what}");
    }

    // Quantized after, the codes are those of the values gathered.
    let u4g64 = affine();
    let of_codes = read(
        dir.path(),
        vec![],
        codes().gather(0, odd()).cast(u4g64.clone()),
        [SIDE, SIDE],
        true,
    );
    let values = TensorContract::new("values", codes().cast(BF16), vec![SIDE, SIDE], BF16);
    let of_values = read(
        dir.path(),
        vec![values.internal()],
        Expr::out("values").gather(0, odd()).cast(u4g64),
        [SIDE, SIDE],
        true,
    );
    assert!(of_values.is_ok(), "{:?}", of_values.err());
    // (by their bits: codes are no floats)
    let bits = |read: Vec<f32>| read.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    assert!(
        of_codes.map(bits) == of_values.map(bits),
        "quantized otherwise"
    );
}

/// MLX's four-bit codes in groups of 64.
fn affine() -> Encoding {
    Encoding::Quant(QuantSpec {
        scheme: QuantScheme::MlxAffineU4,
        logical_dtype: DType::Bf16,
        bits_per_element: 4,
        group_size: 64,
        channel_axis: Some(Axis(1)),
    })
}

/// DeepSeek-V4's draft head reads one plane twice over, under an exponent a
/// 32-square block: joined with itself, each copy is under all of them.
#[test]
fn a_plane_joined_with_itself_takes_its_exponents_twice() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    release(dir.path());
    let twice = Expr::concat(0, vec![Expr::src("mtp.0.h_proj.weight"); 2]).cast(BF16);
    let why = read(dir.path(), vec![], twice.clone(), [SIDE, SIDE], false).expect_err("unnamed");
    assert!(why.contains("`mtp.0.h_proj.scale`"), "{why}");

    let named = [("mtp.0.h_proj.weight", "mtp.0.h_proj.scale")];
    let got = read_under(dir.path(), vec![], twice, [SIDE, SIDE], &named);
    let want: Vec<f32> = (0..SIDE)
        .flat_map(|row| (0..SIDE).map(move |column| (row % 128 / 32 * 8 + column / 32) % 16))
        .map(|step| 2f32.powi(119 + step as i32 - 127))
        .collect();
    assert_eq!(
        got.map(|got| got == want),
        Ok(true),
        "each value under its own block's"
    );
}

/// A contract that scales a plane's values itself does so once: by the factors
/// a cast of the plane read them under already, it is refused.
#[test]
fn values_read_under_their_factors_are_not_scaled_by_them_again() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    release(dir.path());
    let own = |name: &str, expr: Expr, shape: Vec<i64>| {
        TensorContract::new(name, expr, shape, BF16).internal()
    };
    let twice = |factors: &str| {
        let before = vec![
            own("wide", Expr::src(CODES).cast(BF16), vec![SIDE, SIDE]),
            own(
                "gathered",
                Expr::out("wide").slice(0, 0, 128),
                vec![128, SIDE],
            ),
            own("by", Expr::src(factors).cast(BF16), vec![2, 2]),
            own("first", Expr::out("by").slice(0, 0, 1), vec![1, 2]),
        ];
        let scaled = Expr::out("gathered").scale_per_block(Expr::out("first"));
        read(dir.path(), before, scaled, [128, SIDE], true)
    };
    let why = twice(FACTORS).expect_err("its own factors");
    assert!(why.contains(FACTORS) && why.contains("twice"), "{why}");
    // Another's gain is no factor of the codes.
    let first: Vec<f32> = (0..128 * SIDE)
        .map(|at| factor(0, at % SIDE) * 5.0)
        .collect();
    assert_eq!(twice("gain").map(|got| got == first), Ok(true));
}

#[test]
fn a_tensor_holding_the_bare_values_of_fp8_codes_is_refused() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    release(dir.path());
    let codes = || Expr::src(CODES);
    let swapped = || (128..SIDE).chain(0..128).collect::<Vec<i64>>();
    let halves = Expr::concat(
        0,
        vec![codes().slice(0, 128, 128), codes().slice(0, 0, 128)],
    );
    let bare = TensorContract::new(
        "bare",
        codes().gather(0, swapped()).cast(BF16),
        vec![SIDE, SIDE],
        BF16,
    );
    for (what, before, expr, rows) in [
        ("the plane", vec![], codes().cast(BF16), SIDE),
        ("its halves joined", vec![], halves.cast(BF16), SIDE),
        (
            "its rows gathered",
            vec![],
            codes().gather(0, swapped()).cast(BF16),
            SIDE,
        ),
        (
            "quantized",
            vec![],
            codes().gather(0, swapped()).cast(affine()),
            SIDE,
        ),
        (
            "bare values of its rows",
            vec![bare.internal()],
            Expr::out("bare").slice(0, 0, SIDE - 1),
            SIDE - 1,
        ),
    ] {
        // Nothing names the factors: none can be carried.
        let why = read(dir.path(), before, expr, [rows, SIDE], false).expect_err(what);
        assert!(
            why.contains("'w'") && why.contains(CODES) && why.contains("FP8"),
            "{what}: {why}"
        );
    }
    let odd = Expr::src("odd.weight").cast(BF16);
    let why = read(dir.path(), vec![], odd, [SIDE, SIDE], true).expect_err("an unknown name");
    assert!(why.contains("odd.scale_weight"), "{why}");
    // Codes two a byte are refused by their name too, not by their shape alone.
    let packed = Expr::src("packed.weight").cast(BF16);
    let why = read(dir.path(), vec![], packed, [SIDE, SIDE], true).expect_err("two a byte");
    assert!(
        why.contains("`packed.weight`, stored beside `packed.weight_scale`"),
        "{why}"
    );
}
