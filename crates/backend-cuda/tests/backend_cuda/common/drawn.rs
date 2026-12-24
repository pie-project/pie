//! A seeded plane drawn on every core: the one generator walk
//! (`seed * STEP + 1` a value) cut into chunks, each started at its first
//! value's step, jumped to, so the chunks hold what one walk would. A
//! plane is some GB, and an unoptimized test walks it a value at a time.

/// The generator's multiplier: a step takes `seed` to `seed * STEP + 1`.
const STEP: u64 = 6_364_136_223_846_793_005;

/// `n` steps of the generator as one, `seed * times + plus`: the step's
/// powers by squaring, each composed in where `n` has its bit.
fn steps(mut n: u64) -> (u64, u64) {
    let (mut times, mut plus) = (1u64, 0u64);
    let (mut power, mut power_plus) = (STEP, 1u64);
    while n > 0 {
        if n & 1 == 1 {
            times = times.wrapping_mul(power);
            plus = plus.wrapping_mul(power).wrapping_add(power_plus);
        }
        power_plus = power_plus.wrapping_mul(power).wrapping_add(power_plus);
        power = power.wrapping_mul(power);
        n >>= 1;
    }
    (times, plus)
}

/// `fill` over `out` a chunk to each core, told where (in `unit`s of
/// `out`) its chunk starts.
fn in_parallel<T: Send>(out: &mut [T], unit: usize, fill: impl Fn(usize, &mut [T]) + Sync) {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = (out.len() / unit).div_ceil(cores).max(1 << 16) * unit;
    let fill = &fill;
    std::thread::scope(|scope| {
        for (at, chunk) in out.chunks_mut(per).enumerate() {
            scope.spawn(move || fill(at * per / unit, chunk));
        }
    });
}

/// `count` values of the walk from `seed`, each the step's seed mapped by
/// `value`, drawn on every core.
pub fn drawn(seed: u64, count: usize, value: impl Fn(u64) -> u16 + Sync) -> Vec<u16> {
    let mut plane = vec![0u16; count];
    in_parallel(&mut plane, 1, |at, chunk| {
        let (times, plus) = steps(at as u64);
        let mut seed = seed.wrapping_mul(times).wrapping_add(plus);
        for slot in chunk {
            seed = seed.wrapping_mul(STEP).wrapping_add(1);
            *slot = value(seed);
        }
    });
    plane
}

/// `plane`'s values laid as bytes, `W` to a value by `lay`, on every core.
pub fn laid<const W: usize>(plane: &[u16], lay: impl Fn(u16) -> [u8; W] + Sync) -> Vec<u8> {
    let mut bytes = vec![0u8; plane.len() * W];
    in_parallel(&mut bytes, W, |at, chunk| {
        for (value, out) in plane[at..].iter().zip(chunk.as_chunks_mut::<W>().0) {
            *out = lay(*value);
        }
    });
    bytes
}
