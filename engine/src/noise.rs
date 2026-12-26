//! A token drawn as a race: runner i of a row arrives at E_i / p_i, the E_i independent and exponential, and the first one wins. Its
//! chance is exactly p_i, so this is sampling from the softmax. With logits: the largest of l_i / T - ln E_i (Gumbel-max).
//!
//! E_i is a hash of (the request's seed, the token's place in the reply, i). Whoever knows the seed knows it before the target's
//! logits exist: a draft model that adds the same noise to its own logits mostly names the same winner.
//! `kernels/noise.cuh` is the same for the GPU, bit for bit up to the logarithms.

/// How a row's token is drawn
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Draw {
    /// by a uniform number in [0, 1): the token whose stretch holds it, in the order of ids
    At(f64),
    /// by a race with the noise of this key (`row_key`)
    Race(u64),
}

/// The keys, if the draws are races
pub fn keys<const N: usize>(draws: [Draw; N]) -> Option<[u64; N]> {
    let mut k = [0; N];
    for (k, d) in k.iter_mut().zip(draws) {
        let Draw::Race(x) = d else { return None };
        *k = x;
    }
    Some(k)
}

/// LUMA_GUMBEL (default on, 0 off): requests that sample from the whole vocabulary draw by a race
pub fn on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_GUMBEL").is_ok_and(|v| v == "0"));
    *ON
}

/// splitmix64's step and its mixing function
const STEP: u64 = 0x9E37_79B9_7F4A_7C15;

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The key of a reply's `index`-th token
pub fn row_key(seed: u64, index: u64) -> u64 {
    mix(mix(seed.wrapping_add(STEP)).wrapping_add(index.wrapping_mul(0xD1B5_4A32_D192_ED03)))
}

/// 64 random bits for token `id`: output `id` of the splitmix64 generator that starts at `key`
pub fn bits(key: u64, id: u32) -> u64 {
    mix(key.wrapping_add((id as u64 + 1).wrapping_mul(STEP)))
}

/// -ln E of token `id`. E = -ln(1 - u): the winners' E are near 0, where u keeps its full relative precision
pub fn noise(key: u64, id: u32) -> f32 {
    // (u = 0 would beat any token, u = 1 lose to -inf)
    let u = ((bits(key, id) | 1) as f32 * (0.5f32).powi(64)).min(1.0 - f32::EPSILON / 2.0);
    -(-(-u).ln_1p()).ln()
}

/// The winner among `logits`; ties to the lowest id, NaN never, 0 where nothing can win
pub fn race(logits: &[f32], inv_t: f32, key: u64) -> u32 {
    let (mut best, mut id) = (f32::NEG_INFINITY, 0);
    for (i, &l) in logits.iter().enumerate() {
        let v = l * inv_t + noise(key, i as u32);
        if v > best {
            (best, id) = (v, i as u32);
        }
    }
    id
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// whether `seen` counts can come from the probabilities `p`: chi-square, tokens expected under 20 times taken together
    pub(crate) fn fits(seen: &[u64], p: &[f64]) -> Result<(), String> {
        let n = seen.iter().sum::<u64>() as f64;
        let (mut stat, mut cells, mut rest) = (0.0, 0usize, (0.0, 0.0));
        for (&s, &p) in seen.iter().zip(p) {
            if p * n >= 20.0 {
                stat += (s as f64 - p * n).powi(2) / (p * n);
                cells += 1;
            } else {
                rest = (rest.0 + s as f64, rest.1 + p * n);
            }
        }
        if rest.1 >= 20.0 {
            stat += (rest.0 - rest.1).powi(2) / rest.1;
            cells += 1;
        } else if rest.0 > rest.1 + 6.0 * rest.1.sqrt() + 6.0 {
            return Err(format!("{} rare tokens where {:.2} are expected", rest.0, rest.1));
        }
        // (Wilson and Hilferty: the cube root of a chi-square over its degrees of freedom is nearly normal)
        let k = cells.saturating_sub(1).max(1) as f64;
        let z = ((stat / k).cbrt() - (1.0 - 2.0 / (9.0 * k))) / (2.0 / (9.0 * k)).sqrt();
        if z < 4.0 { Ok(()) } else { Err(format!("chi-square {stat:.1} over {k} degrees of freedom, z {z:.1}")) }
    }

    pub(crate) fn softmax(l: &[f32], inv_t: f64) -> Vec<f64> {
        let m = l.iter().copied().filter(|x| !x.is_nan()).fold(f32::NEG_INFINITY, f32::max) as f64;
        let w: Vec<f64> = l.iter().map(|&x| if x.is_nan() { 0.0 } else { ((x as f64 - m) * inv_t).exp() }).collect();
        let s: f64 = w.iter().sum();
        w.iter().map(|x| x / s).collect()
    }

    /// logits of several shapes: flat, falling, one far ahead, two level behind a gap, with some impossible
    pub(crate) fn shapes(n: usize) -> Vec<Vec<f32>> {
        let far = |i: usize| (i * 7919 + 13) % n;
        let mut v: Vec<Vec<f32>> = vec![vec![1.5; n], (0..n).map(|i| -0.4 * i as f32).collect(), vec![0.0; n], vec![-30.0; n], (0..n).map(|i| ((far(i) % 97) as f32) * 0.1).collect()];
        v[2][far(3)] = (n as f32).ln() + 6.0;
        (v[3][far(1)], v[3][far(2)], v[3][far(5)]) = (4.0, 4.0, 0.0);
        for i in (0..n).step_by(3) {
            v[4][i] = f32::NEG_INFINITY;
        }
        v[4][1] = f32::NAN;
        v
    }

    #[test]
    fn the_bits_are_splitmix64s() {
        // the generator's published first outputs from state 0, and the server's own generator elsewhere
        assert_eq!([bits(0, 0), bits(0, 1), bits(0, 2)], [0xE220_A839_7B1D_CDAF, 0x6E78_9E6A_A1B9_65F4, 0x06C4_5D18_8009_454F]);
        let mut r = crate::server::sample::Rng::new(0xdead_beef_1234);
        assert!((0..1000).all(|i| bits(0xdead_beef_1234, i) == r.next_u64()));
    }

    #[test]
    fn keys_differ_by_seed_and_place() {
        let keys: std::collections::HashSet<u64> = (0..64).flat_map(|s| (0..512).map(move |i| row_key(s, i))).collect();
        assert_eq!(keys.len(), 64 * 512);
    }

    #[test]
    fn the_race_draws_from_the_softmax() {
        for (k, l) in shapes(61).iter().enumerate() {
            for inv_t in [1.0f64, 0.5, 1.0 / 0.3] {
                let mut seen = vec![0u64; l.len()];
                (0..60_000).for_each(|i| seen[race(l, inv_t as f32, row_key(k as u64, i)) as usize] += 1);
                fits(&seen, &softmax(l, inv_t)).unwrap_or_else(|e| panic!("shape {k}, 1 / T {inv_t}: {e}"));
            }
        }
    }

    #[test]
    fn rows_are_independent() {
        // the winners of two neighbouring places of a reply, and of the same place under neighbouring seeds
        let l = [0.0f32, 0.7, -0.4, 0.2];
        let p = softmax(&l, 1.0);
        let both: Vec<f64> = (0..16).map(|i| p[i / 4] * p[i % 4]).collect();
        for other in [|s: u64, i: u64| row_key(s, i + 1), |s: u64, i: u64| row_key(s + 1, i)] {
            let mut seen = [0u64; 16];
            for i in 0..100_000 {
                seen[4 * race(&l, 1.0, row_key(9, 2 * i)) as usize + race(&l, 1.0, other(9, 2 * i)) as usize] += 1;
            }
            fits(&seen, &both).unwrap();
        }
    }

    #[test]
    fn impossible_tokens_never_win() {
        let no = f32::NEG_INFINITY;
        for i in 0..2000 {
            let key = row_key(3, i);
            assert_eq!(race(&[no, f32::NAN, -80.0, no], 1.0, key), 2);
            assert_eq!(race(&[no, f32::NAN], 1.0, key), 0);
            assert_eq!(race(&[1.0, f32::INFINITY, 5.0, f32::INFINITY], 1.0, key), 1);
        }
    }
}
