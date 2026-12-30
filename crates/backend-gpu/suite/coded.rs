//! An artifact whose weights are stored in codes, and one of the same values in
//! bf16: a dense projection and a routed bank under a small program, each told
//! the precision it computes in.

use std::path::Path;

use poem::Dtype;

pub const HIDDEN: u64 = 256;
pub const EXPERTS: u64 = 2;
pub const VOCAB: u64 = 128;

pub const MODEL: &str = r#"
def named(word):
    return getattr(dtype, word) if word != None else None

def forward(s, inputs):
    x = s.up(s.embed(inputs.tokens()))
    routes, weights = ops.linear.moe_route(s.router(x), 2, 1, routing.softmax())
    y = ops.linear.weighted_sum(ops.linear.indexed_matmul(x, s.bank, routes, 1), weights)
    output("logits", y.read())

def model(dtype = None, experts_dtype = None):
    return program(
        struct(
            embed = embed(128, 256),
            up = linear(256, 256, dtype = named(dtype)),
            router = linear(256, 2),
            bank = expert_bank(2, 256, 256, dtype = named(experts_dtype)),
        ),
        forward,
    )
"#;

/// The weights stored, by name, each with its shape.
pub fn weights() -> [(&'static str, Vec<u64>); 4] {
    [
        ("bank", vec![EXPERTS, HIDDEN, HIDDEN]),
        ("embed", vec![VOCAB, HIDDEN]),
        ("router", vec![EXPERTS, HIDDEN]),
        ("up", vec![HIDDEN, HIDDEN]),
    ]
}

/// Block-FP8 codes of `shape` under an exponent a `rows` x `columns` block,
/// and the values they hold.
fn fp8(shape: &[u64], (rows, columns): (u32, u32)) -> (Vec<Vec<u8>>, Vec<f32>) {
    let (rows, columns) = (rows as usize, columns as usize);
    let [over @ .., n, k] = shape else {
        panic!("a matrix, not {shape:?}")
    };
    let (n, k) = (*n as usize, *k as usize);
    let banks = over.iter().product::<u64>() as usize;
    let mut bits = seeded(0x0f98);
    let codes: Vec<u8> = (0..banks * n * k)
        .map(|_| {
            let bits = bits();
            ((bits & 0x80) | (0x18 + (bits >> 8) % 0x28)) as u8
        })
        .collect();
    let blocks = k / columns;
    let exponents: Vec<u8> = (0..banks * (n / rows) * blocks)
        .map(|_| (118 + bits() % 6) as u8)
        .collect();
    let values = (codes.iter().enumerate())
        .map(|(at, code)| {
            let (row, column) = (at / k % n, at % k);
            let block = at / (n * k) * (n / rows) + row / rows;
            let exponent = exponents[block * blocks + column / columns];
            e4m3(*code) * f32::powi(2.0, i32::from(exponent) - 127)
        })
        .collect();
    (vec![codes, exponents], values)
}

/// Block-FP8 codes of `shape` under an f32 factor a 128x128 block, and the
/// values they hold.
fn tile128(shape: &[u64]) -> (Vec<Vec<u8>>, Vec<f32>) {
    let (mut planes, values) = fp8(shape, (128, 128));
    let factors = planes[1]
        .iter()
        .flat_map(|exponent| f32::powi(2.0, i32::from(*exponent) - 127).to_le_bytes());
    planes[1] = factors.collect();
    (planes, values)
}

/// Bits after bits, the same from the same `seed`.
fn seeded(mut seed: u64) -> impl FnMut() -> u64 {
    move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        seed >> 33
    }
}

pub fn bf16(values: &[f32]) -> Vec<Vec<u8>> {
    let each = values.iter().flat_map(|v| {
        assert_eq!(v.to_bits() & 0xffff, 0, "{v} is no bf16");
        ((v.to_bits() >> 16) as u16).to_le_bytes()
    });
    vec![each.collect()]
}

/// MXFP4 codes of `shape`, two a byte, the low nibble first, under an exponent
/// a 32 of each row, and the values they hold.
pub fn mxfp4(shape: &[u64]) -> (Vec<Vec<u8>>, Vec<f32>) {
    let mut bits = seeded(0x4d58);
    let count = shape.iter().product::<u64>() as usize;
    let codes: Vec<u8> = (0..count / 2).map(|_| bits() as u8).collect();
    let exponents: Vec<u8> = (0..count / 32).map(|_| (120 + bits() % 4) as u8).collect();
    let values = (0..count).map(|at| {
        let value = e2m1(codes[at / 2] >> (at % 2 * 4) & 15);
        value * f32::powi(2.0, i32::from(exponents[at / 32]) - 127)
    });
    let values = values.collect();
    (vec![codes, exponents], values)
}

/// NVFP4 codes of `shape`, two a byte, the low nibble first, under an e4m3
/// gain a 16 of each row, those under an f32 scale a row, and the values they
/// hold.
fn nvfp4(shape: &[u64]) -> (Vec<Vec<u8>>, Vec<f32>) {
    let mut bits = seeded(0x4e56);
    let count = shape.iter().product::<u64>() as usize;
    let k = *shape.last().expect("a matrix") as usize;
    let codes: Vec<u8> = (0..count / 2).map(|_| bits() as u8).collect();
    let gains: Vec<u8> = (0..count / 16)
        .map(|_| (0x30 + bits() % 0x18) as u8)
        .collect();
    let scales: Vec<f32> = (0..count / k)
        .map(|_| f32::powi(2.0, -7 - (bits() % 3) as i32))
        .collect();
    let values = (0..count).map(|at| {
        let value = e2m1(codes[at / 2] >> (at % 2 * 4) & 15);
        value * e4m3(gains[at / 16]) * scales[at / k]
    });
    let values = values.collect();
    let scales = scales.iter().flat_map(|scale| scale.to_le_bytes());
    (vec![codes, gains, scales.collect()], values)
}

fn e2m1(code: u8) -> f32 {
    let value = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
    if code & 8 != 0 { -value } else { value }
}

/// A normal e4m3 code's value.
fn e4m3(code: u8) -> f32 {
    let value = (1.0 + f32::from(code & 7) / 8.0) * f32::powi(2.0, i32::from(code >> 3 & 15) - 7);
    if code >> 7 == 1 { -value } else { value }
}

/// The artifact at `path`, each of `stored` in its format's codes, or, where
/// `plain`, in bf16 as the values they hold; the rest are bf16.
pub fn write(path: &Path, stored: &[(&str, Dtype, bool)]) {
    let mut writer = ztensor::Writer::create(path).expect("the file opens");
    for (name, shape) in weights() {
        let coded = stored.iter().find(|(coded, ..)| *coded == name);
        let (dtype, planes) = if let Some(&(_, at, plain)) = coded {
            let (planes, values) = match at.fp8_blocks() {
                Some(blocks) => fp8(&shape, blocks),
                None if at == Dtype::E4m3tile128 => tile128(&shape),
                None if at == Dtype::Nvfp4 => nvfp4(&shape),
                None => mxfp4(&shape),
            };
            if plain {
                (Dtype::Bf16, bf16(&values))
            } else {
                (at, planes)
            }
        } else {
            let mut bits = seeded(name.len() as u64 * 977 + 5);
            let values: Vec<f32> = (0..shape.iter().product::<u64>())
                .map(|_| {
                    let unit = (bits() as f32 / (1u64 << 31) as f32) - 0.5;
                    f32::from_bits(unit.to_bits() & 0xffff_0000)
                })
                .collect();
            (Dtype::Bf16, bf16(&values))
        };
        let term = ztensor::Term::parse(dtype.term()).expect("its format is a type");
        writer
            .object(name, |o| {
                o.shape(shape.clone())
                    .term(term)
                    .planes(planes.iter().map(Vec::as_slice))
            })
            .unwrap_or_else(|why| panic!("`{name}` lands: {why}"));
    }
    writer.finish().expect("the file closes");
}
