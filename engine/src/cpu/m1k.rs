//! EXL3 mul1 routed experts on the CPU (turboderp's exllamav3 quants, GGUF types 1020-1023; crate::t16
//! for the format). A matrix is T16's `trellis | suh | svh` (tiles by column, each tile's bytes in stream order); a tile
//! position holds input r, output c at `t16::m1_pos(r, c)` (exllamav3's tensor-core order) and its weight is the
//! exact affine value of B = byte sum of `state * 0x83DCD12D`: (887 (B - 510) - 238) / 2^17 (exllamav3 rounds it to
//! fp16: |difference| <= 2^-10).
//!
//! The activations are T16's (`t16k::prep_group`: x * suh, Hadamard, int8 per 256 inputs) plus quad words
//! [q q q q] (`prep_group` here); `gemv` gives the raw dot products of tile columns nb0..nb1: per output and 256-group
//! the exact integers A = sum q B, I = A - 510 s, then f += d (887/2^17 I - 238/2^17 s) (fused: fmsub, fmadd), groups
//! in ascending order; `t16k::post_block` applies the output Hadamard and svh. The AVX-512 VBMI kernel and the
//! scalar decode give the same bits.

use super::t16k::{Act, multi};
use crate::t16;

/// 887 / 2^17 and 238 / 2^17 (exact in f32): w = C_B (B - 510) - C_1
pub const C_B: f32 = 887.0 / 131072.0;
pub const C_1: f32 = 238.0 / 131072.0;

fn hend(k2: usize, p: usize) -> usize {
    if k2 % 2 == 1 { (p + 1) * (k2 / 2) + (p + 1) / 2 } else { (p + 1) * (k2 / 2) }
}

/// LUMA_M1K_PREP (default on; 0: legacy prep_group + dynamic Phase-1 atomic)
pub(super) fn prep_opt() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_M1K_PREP").is_ok_and(|v| v == "0"));
    *ON
}

/// plain AVX2 kernel (AMD Zen 2 / Zen 3, Intel before Alder Lake): no VNNI of either kind. LUMA_T16_ISA=avx2 forces it.
fn simd_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("LUMA_T16_ISA").as_deref() != Ok("scalar")
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        });
        *ON && !simd() && !simd_vnni()
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// one 256-input group (`x`: its values): direct AVX-512 x1/x2 packing for `n_toks` active tokens when SIMD is active and
/// `LUMA_M1K_PREP != 0`, skipping dead `x4` and unused `x2`/`x1` stores; bit-identical to `prep_group`
pub fn prep_group_for(x: &[f32], suh: &[u8], gr: usize, a: &mut Act, n_toks: usize) {
    if prep_opt() && (simd() || simd_vnni() || simd_avx2()) {
        // (the plain AVX2 kernel reads x2 for any number of tokens)
        let (wx1, wx2) = if simd_avx2() {
            (false, true)
        } else if !multi() || n_toks < 4 {
            (true, false)
        } else if n_toks % 8 == 0 || n_toks % 8 >= 4 {
            (false, true)
        } else {
            (true, true)
        };
        if super::t16k::prep_group_m1_fast(x, suh, gr, a, wx1, wx2) {
            return;
        }
    }
    prep_group(x, suh, gr, a);
}

/// one 256-input group (`x`: its values): t16k::prep_group, then the group's quad words and 16-bit pair words (`a.x1` sized k and `a.x2`
/// k / 2 beforehand, as x4 / d / s)
pub fn prep_group(x: &[f32], suh: &[u8], gr: usize, a: &mut Act) {
    super::t16k::prep_group(x, suh, gr, a);
    assert!(a.x1.len() >= 256 * (gr + 1) && a.x2.len() >= 128 * (gr + 1), "m1k::prep_group: x1 / x2 hold {} / {} words", a.x1.len(), a.x2.len());
    for i in 0..256 {
        let q = (a.x4[128 * gr + i / 2] >> (16 * (i % 2))) as u8 as u32;
        a.x1[256 * gr + i] = q.wrapping_mul(0x0101_0101) as i32;
    }
    for m in 0..128 {
        let p = a.x4[128 * gr + m] as u32;
        a.x2[128 * gr + m] = ((p as u8 as i8 as i16 as u16 as u32) | ((p >> 16) as u8 as i8 as i16 as u16 as u32) << 16) as i32;
    }
}

pub fn prep(x: &[f32], suh: &[u8], k: usize, a: &mut Act) {
    a.x4.resize(k / 2, 0);
    a.x1.resize(k, 0);
    a.x2.resize(k / 2, 0);
    a.d.resize(k / 256, 0.0);
    a.s.resize(k / 256, 0);
    for gr in 0..k / 256 {
        prep_group(&x[256 * gr..], suh, gr, a);
    }
}

/// the AVX-512 VBMI kernel wherever the CPU has its features (read once): LUMA_T16_ISA=scalar forces the scalar decode
/// (T16's too); its other values choose T16's kernel only
fn simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            !matches!(std::env::var("LUMA_T16_ISA").as_deref(), Ok("scalar" | "avx2"))
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("avx512vbmi")
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        });
        *ON
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// AVX2 + AVX-VNNI fallback kernel for Intel desktop CPUs (Arrow Lake / Raptor Lake / Alder Lake) without AVX-512.
fn simd_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            !matches!(std::env::var("LUMA_T16_ISA").as_deref(), Ok("scalar" | "avx2"))
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("avxvnni")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        });
        *ON
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// raw outputs of tile columns nb0..nb1 into out[(nb - nb0) * 16 ..]
pub fn gemv(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32]) {
    gemv_groups(m, k2, k, n, a, nb0, nb1, out, 0, k / 256)
}

/// gemv over the input groups g0..g1 only, adding to out's partial sums when g0 > 0 (bit for bit gemv when chained)
#[allow(clippy::too_many_arguments)]
pub fn gemv_groups(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
    assert!(g0 < g1 && g1 <= k / 256);
    #[cfg(target_arch = "x86_64")]
    if simd() {
        return unsafe { zmmv::gemv(m, k2, k, n, a, nb0, nb1, out, g0, g1) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd_vnni() {
        return unsafe { ymmv::gemv(m, k2, k, n, a, nb0, nb1, out, g0, g1) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd_avx2() {
        return unsafe { ymm::gemv_multi(m, k2, k, n, &[a], nb0, nb1, &mut [out], g0, g1) };
    }
    gemv_scalar_g(m, k2, k, n, a, nb0, nb1, out, g0, g1)
}

/// gemv for several tokens on the same columns, each tile decoded once per up to 8 tokens (bit for bit gemv per token)
#[allow(clippy::too_many_arguments)]
pub fn gemv_multi(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]]) {
    gemv_multi_groups(m, k2, k, n, acts, nb0, nb1, outs, 0, k / 256)
}

/// gemv_multi over the input groups g0..g1 (see gemv_groups)
#[allow(clippy::too_many_arguments)]
pub fn gemv_multi_groups(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
    assert!(g0 < g1 && g1 <= k / 256);
    #[cfg(target_arch = "x86_64")]
    if multi() && simd() {
        return unsafe { zmmv::gemv_multi(m, k2, k, n, acts, nb0, nb1, outs, g0, g1) };
    }
    #[cfg(target_arch = "x86_64")]
    if multi() && simd_vnni() {
        return unsafe { ymmv::gemv_multi(m, k2, k, n, acts, nb0, nb1, outs, g0, g1) };
    }
    #[cfg(target_arch = "x86_64")]
    if multi() && simd_avx2() {
        return unsafe { ymm::gemv_multi(m, k2, k, n, acts, nb0, nb1, outs, g0, g1) };
    }
    for (a, o) in acts.iter().zip(outs.iter_mut()) {
        gemv_groups(m, k2, k, n, a, nb0, nb1, o, g0, g1);
    }
}

/// the scalar decode (reference and fallback), from the pair words: bit for bit the SIMD kernel
pub fn gemv_scalar(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32]) {
    gemv_scalar_g(m, k2, k, n, a, nb0, nb1, out, 0, k / 256)
}

#[allow(clippy::too_many_arguments)]
fn gemv_scalar_g(m: &[u8], k2: usize, k: usize, _n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
    let (kt, tb) = (k / 16, t16::tile_bytes(k2));
    for nb in nb0..nb1 {
        for c in 0..16 {
            let mut f = if g0 == 0 { 0f32 } else { out[(nb - nb0) * 16 + c] };
            for gr in g0..g1 {
                let mut acc = 0i32;
                for kb in 16 * gr..16 * gr + 16 {
                    let tile = &m[(nb * kt + kb) * tb..][..tb];
                    for r in 0..16 {
                        let b = t16::m1_bsum(t16::state(tile, k2, t16::m1_pos(r, c)));
                        let q = (a.x4[8 * kb + r / 2] >> (16 * (r % 2))) as i8;
                        acc += b as i32 * q as i32;
                    }
                }
                let s = a.s[gr];
                f = a.d[gr].mul_add(C_B.mul_add((acc - 510 * s) as f32, -(C_1 * s as f32)), f);
            }
            out[(nb - nb0) * 16 + c] = f;
        }
    }
}

/// AVX-512 F / BW / VBMI / VNNI: a tile in one zmm (k2 = 5 / 6: 64 + 16 / 32 bytes, vpermi2b), lanes = its 16 output columns.
/// Inputs {2g, 2g+1, 2g+8, 2g+9} of output c are stream positions p0 .. p0 + 3, p0 = 32 (c & 7) + 8 g + 4 (c >> 3);
/// their four 16-bit windows lie in the 4 stream bytes ending at byte E = (end(p0 + 3) - 1) / 8, read as the
/// big-endian dword D (16 + 8 + 7 <= 32 bits): window i = (D >> 8 E + 8 - end(p0 + i)) & 0xFFFF. Per tile four vpermb
/// gather D for all 16 columns; per input one zero-masked vpmultishiftqb (the window's two bytes from D's bits s and
/// s + 8 of the qword, bytes 2 and 3 of each dword zeroed), vpmulld by 0x83DCD12D, and per token one vpdpbusd of the
/// four product bytes with the broadcast quad word [q q q q]: q B per lane, exactly. From PACK_MIN tokens two windows'
/// byte sums are packed into one dword (B <= 1020) and each token takes one vpdpwssd per two windows with its 16-bit
/// pair word [q, q'] instead. (vpmultishiftqb instead of vpsrld + vpshrdvw: one-token in-cache rate K1.5 / 2 / 2.5
/// +2 / +1 / +9%, two tokens -2%, more +1..3%; the packed products from 4 tokens: T=4 +13%, T=6 +29%, T=8 +35%;
/// cpubench t16 on the 9950X.)
#[cfg(target_arch = "x86_64")]
mod zmmv {
    use super::*;
    use std::arch::x86_64::*;

    /// per k2 (3..=6) and input quad g: vpermb indices (lane c's dword byte b, low first = stream byte E - b, mod the
    /// tile) and per window i the vpmultishiftqb controls (lane c's bytes 0, 1 = bits s, s + 8 of its dword within
    /// the qword, s = its right shift)
    struct Tab {
        idx: [[u8; 64]; 4],
        ms: [[[u8; 64]; 4]; 4],
    }

    const K2S: [usize; 5] = [3, 4, 5, 6, 8];
    static TABS: std::sync::LazyLock<[Tab; 5]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|j| {
            let (k2, tb) = (K2S[j], 16 * K2S[j]);
            let mut t = Tab { idx: [[0; 64]; 4], ms: [[[0; 64]; 4]; 4] };
            for g in 0..4 {
                for c in 0..16 {
                    let p0 = 32 * (c & 7) + 8 * g + 4 * (c >> 3);
                    let e: [usize; 4] = std::array::from_fn(|i| hend(k2, p0 + i));
                    let eb = (e[3] - 1) / 8;
                    assert!(8 * eb + 8 + 16 - e[0] <= 32, "k2 {k2}: the windows of positions {p0}..={} exceed a dword", p0 + 3);
                    for b in 0..4 {
                        t.idx[g][4 * c + b] = ((eb + tb - b) % tb) as u8;
                    }
                    for i in 0..4 {
                        let s = 32 * (c & 1) + 8 * eb + 8 - e[i];
                        t.ms[g][i][4 * c] = s as u8;
                        t.ms[g][i][4 * c + 1] = (s + 8) as u8;
                    }
                }
            }
            t
        })
    });

    /// tokens from which a tile's byte sums are packed for vpdpwssd (one per token and two products) instead of one
    /// vpdpbusd per token and product: per 32 weights 7 + N instructions instead of 4 + 2 N
    const PACK_MIN: usize = 4;

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_n<const N: usize, const K2: usize>(m: &[u8], k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            let tab = &TABS[if K2 == 8 { 4 } else { K2 - 3 }];
            let iv: [__m512i; 4] = std::array::from_fn(|g| _mm512_loadu_si512(tab.idx[g].as_ptr() as *const __m512i));
            let sv: [[__m512i; 4]; 4] = std::array::from_fn(|g| std::array::from_fn(|i| _mm512_loadu_si512(tab.ms[g][i].as_ptr() as *const __m512i)));
            let (kt, tb) = (k / 16, 16 * K2);
            let mul = _mm512_set1_epi32(t16::MUL1 as i32);
            let ones = _mm512_set1_epi32(0x0101_0101);
            let pack = N >= PACK_MIN;
            let x: [*const i32; N] = std::array::from_fn(|i| if pack { acts[i].x2.as_ptr() } else { acts[i].x1.as_ptr() });
            let cb = _mm512_set1_ps(C_B);
            for nb in nb0..nb1 {
                let mut f = [_mm512_setzero_ps(); N];
                if g0 > 0 {
                    for i in 0..N {
                        f[i] = _mm512_loadu_ps(outs[i].as_ptr().add((nb - nb0) * 16));
                    }
                }
                let col = m.as_ptr().add(nb * kt * tb);
                for gr in g0..g1 {
                    // integer chains (any order is exact): N = 1 eight (window i, quad g odd / even); packed two per
                    // token (input pair h); else four per token (window i)
                    let mut acc = [_mm512_setzero_si512(); 16];
                    for kb in 16 * gr..16 * gr + 16 {
                        let t = col.add(kb * tb);
                        // the tile (k2 = 3: 48 bytes and 16 past it, inside the matrix's suh; k2 = 6: 96 bytes, the
                        // windows of 4 positions exactly fill a dword: 16 + 9 + 7 bits)
                        let lo = _mm512_loadu_si512(t as *const __m512i);
                        let hi = match K2 {
                            5 => _mm512_zextsi128_si512(_mm_loadu_si128(t.add(64) as *const __m128i)),
                            6 => _mm512_zextsi256_si512(_mm256_loadu_si256(t.add(64) as *const __m256i)),
                            8 => _mm512_loadu_si512(t.add(64) as *const __m512i),
                            _ => lo,
                        };
                        for g in 0..4 {
                            let d = if K2 >= 5 { _mm512_permutex2var_epi8(lo, iv[g], hi) } else { _mm512_permutexvar_epi8(iv[g], lo) };
                            let p: [__m512i; 4] = std::array::from_fn(|i| _mm512_mullo_epi32(_mm512_maskz_multishift_epi64_epi8(0x3333_3333_3333_3333, sv[g][i], d), mul));
                            if pack {
                                // windows 2h, 2h + 1 = inputs 2g + 8h, + 1: their byte sums B as the dword's 16-bit halves
                                // (B <= 1020), times the pair [q, q'] (x2 word g + 4h of the tile row)
                                for h in 0..2 {
                                    let bb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[2 * h + 1], ones);
                                    let pk = _mm512_dpbusd_epi32(_mm512_slli_epi32::<16>(bb), p[2 * h], ones);
                                    for j in 0..N {
                                        acc[h * N + j] = _mm512_dpwssd_epi32(acc[h * N + j], pk, _mm512_set1_epi32(*x[j].add(8 * kb + g + 4 * h)));
                                    }
                                }
                            } else {
                                for i in 0..4 {
                                    let r = 2 * g + (i & 1) + 8 * (i >> 1);
                                    for j in 0..N {
                                        let c = if N == 1 { i + 4 * (g & 1) } else { i * N + j };
                                        acc[c] = _mm512_dpbusd_epi32(acc[c], p[i], _mm512_set1_epi32(*x[j].add(16 * kb + r)));
                                    }
                                }
                            }
                        }
                    }
                    for j in 0..N {
                        let a = if N == 1 {
                            let s4: [__m512i; 4] = std::array::from_fn(|i| _mm512_add_epi32(acc[i], acc[i + 4]));
                            _mm512_add_epi32(_mm512_add_epi32(s4[0], s4[1]), _mm512_add_epi32(s4[2], s4[3]))
                        } else if pack {
                            _mm512_add_epi32(acc[j], acc[N + j])
                        } else {
                            _mm512_add_epi32(_mm512_add_epi32(acc[j], acc[N + j]), _mm512_add_epi32(acc[2 * N + j], acc[3 * N + j]))
                        };
                        let s = *acts[j].s.get_unchecked(gr);
                        let iw = _mm512_sub_epi32(a, _mm512_set1_epi32(510 * s));
                        let dd = _mm512_set1_ps(*acts[j].d.get_unchecked(gr));
                        f[j] = _mm512_fmadd_ps(dd, _mm512_fmsub_ps(cb, _mm512_cvtepi32_ps(iw), _mm512_set1_ps(C_1 * s as f32)), f[j]);
                    }
                }
                for i in 0..N {
                    _mm512_storeu_ps(outs[i].as_mut_ptr().add((nb - nb0) * 16), f[i]);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_nk<const N: usize>(m: &[u8], k2: usize, k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            match k2 {
                3 => gemv_n::<N, 3>(m, k, acts, nb0, nb1, outs, g0, g1),
                4 => gemv_n::<N, 4>(m, k, acts, nb0, nb1, outs, g0, g1),
                5 => gemv_n::<N, 5>(m, k, acts, nb0, nb1, outs, g0, g1),
                6 => gemv_n::<N, 6>(m, k, acts, nb0, nb1, outs, g0, g1),
                8 => gemv_n::<N, 8>(m, k, acts, nb0, nb1, outs, g0, g1),
                _ => unreachable!("m1k: unsupported k2={k2}"),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &[f32]) {
        assert!(((3..=6).contains(&k2) || k2 == 8) && m.len() >= t16::trellis_bytes(k2, k, n) + 16 && nb0 < nb1 && nb1 <= n / 16);
        assert!(a.x1.len() >= k && a.x2.len() >= k / 2 && a.d.len() >= k / 256 && a.s.len() >= k / 256 && out.len() >= 16 * (nb1 - nb0));
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
        unsafe {
            check(m, k2, k, n, a, nb0, nb1, out);
            gemv_nk::<1>(m, k2, k, &[a], nb0, nb1, &mut [out], g0, g1)
        }
    }

    /// chunks of up to 8 tokens per decode of a tile
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv_multi(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            assert_eq!(acts.len(), outs.len());
            for (a, o) in acts.iter().zip(outs.iter()) {
                check(m, k2, k, n, a, nb0, nb1, o);
            }
            let mut i = 0;
            while i < acts.len() {
                let (a, o) = (&acts[i..], &mut outs[i..]);
                i += match a.len() {
                    1 => { gemv_nk::<1>(m, k2, k, a, nb0, nb1, o, g0, g1); 1 }
                    2 => { gemv_nk::<2>(m, k2, k, a, nb0, nb1, o, g0, g1); 2 }
                    3 => { gemv_nk::<3>(m, k2, k, a, nb0, nb1, o, g0, g1); 3 }
                    4 => { gemv_nk::<4>(m, k2, k, a, nb0, nb1, o, g0, g1); 4 }
                    5 => { gemv_nk::<5>(m, k2, k, a, nb0, nb1, o, g0, g1); 5 }
                    6 => { gemv_nk::<6>(m, k2, k, a, nb0, nb1, o, g0, g1); 6 }
                    7 => { gemv_nk::<7>(m, k2, k, a, nb0, nb1, o, g0, g1); 7 }
                    _ => { gemv_nk::<8>(m, k2, k, a, nb0, nb1, o, g0, g1); 8 }
                };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod ymmv {
    use super::*;
    use std::arch::x86_64::*;

    /// Compile-time tile stream parameters for `(K2, G)`:
    /// - `BASE`: signed byte offset `eb_a - 3` for lane `l = 0` (`l > 0` adds `2 * K2 * l`, always in-bounds)
    /// - `DELTA`: `eb_b - eb_a` (constant across all 8 lanes `l`; 0, 1, or 2)
    /// - `SH0`, `SH1`: right-shift counts for windows `i = 0..4` of half 0 (`c = 0..7`) and half 1 (`c = 8..15`)
    #[inline(always)]
    const fn hend_c(k2: usize, p: usize) -> usize {
        if k2 % 2 == 1 { (p + 1) * (k2 / 2) + (p + 1) / 2 } else { (p + 1) * (k2 / 2) }
    }

    #[inline(always)]
    pub(super) const fn params(k2: usize, g: usize) -> (isize, usize, [i32; 4], [i32; 4]) {
        let p0a = 8 * g;
        let p0b = 8 * g + 4;
        let ea = (hend_c(k2, p0a + 3) - 1) / 8;
        let eb = (hend_c(k2, p0b + 3) - 1) / 8;
        let sh0 = [
            (8 * ea + 8 - hend_c(k2, p0a)) as i32,
            (8 * ea + 8 - hend_c(k2, p0a + 1)) as i32,
            (8 * ea + 8 - hend_c(k2, p0a + 2)) as i32,
            (8 * ea + 8 - hend_c(k2, p0a + 3)) as i32,
        ];
        let sh1 = [
            (8 * eb + 8 - hend_c(k2, p0b)) as i32,
            (8 * eb + 8 - hend_c(k2, p0b + 1)) as i32,
            (8 * eb + 8 - hend_c(k2, p0b + 2)) as i32,
            (8 * eb + 8 - hend_c(k2, p0b + 3)) as i32,
        ];
        (ea as isize - 3, eb - ea, sh0, sh1)
    }

    #[inline(always)]
    unsafe fn load_q<const K2: usize, const G: usize, const L: usize>(t: *const u8) -> i64 {
        unsafe {
            let (base, _, _, _) = params(K2, G);
            let off = base + (L * 2 * K2) as isize;
            let tb = 16 * K2;
            if off >= 0 {
                core::ptr::read_unaligned(t.add(off as usize) as *const u64) as i64
            } else if off == -1 {
                ((*t.add(tb - 1) as u64) | (core::ptr::read_unaligned(t as *const u64) << 8)) as i64
            } else if off == -2 {
                ((core::ptr::read_unaligned(t.add(tb - 2) as *const u16) as u64)
                    | (core::ptr::read_unaligned(t as *const u64) << 16)) as i64
            } else {
                (((core::ptr::read_unaligned(t.add(tb - 3) as *const u32) & 0x00FF_FFFF) as u64)
                    | (core::ptr::read_unaligned(t as *const u64) << 24)) as i64
            }
        }
    }

    /// Loads both big-endian dword vectors `(d0, d1)` for quad `G` using 8 unaligned `u64` loads,
    /// zero branches, and zero stack-array store-to-load stalls. Retained for `mod ymm` (`K2 == 8`).
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn load_d_pair<const K2: usize, const G: usize>(t: *const u8) -> (__m256i, __m256i) {
        unsafe {
            let (_, delta, _, _) = params(K2, G);
            let p0 = _mm256_setr_epi64x(
                load_q::<K2, G, 0>(t),
                load_q::<K2, G, 1>(t),
                load_q::<K2, G, 2>(t),
                load_q::<K2, G, 3>(t),
            );
            let p1 = _mm256_setr_epi64x(
                load_q::<K2, G, 4>(t),
                load_q::<K2, G, 5>(t),
                load_q::<K2, G, 6>(t),
                load_q::<K2, G, 7>(t),
            );
            if delta == 0 {
                let b0 = _mm256_setr_epi8(
                    3, 2, 1, 0, -1, -1, -1, -1, 11, 10, 9, 8, -1, -1, -1, -1,
                    3, 2, 1, 0, -1, -1, -1, -1, 11, 10, 9, 8, -1, -1, -1, -1,
                );
                let s0 = _mm256_shuffle_epi8(p0, b0);
                let s1 = _mm256_shuffle_epi8(p1, b0);
                let perm = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
                let d0 = _mm256_permute2x128_si256(
                    _mm256_permutevar8x32_epi32(s0, perm),
                    _mm256_permutevar8x32_epi32(s1, perm),
                    0x20,
                );
                (d0, d0)
            } else {
                let d = delta as i8;
                let shuf = _mm256_setr_epi8(
                    3, 2, 1, 0, 3 + d, 2 + d, 1 + d, d,
                    11, 10, 9, 8, 11 + d, 10 + d, 9 + d, 8 + d,
                    3, 2, 1, 0, 3 + d, 2 + d, 1 + d, d,
                    11, 10, 9, 8, 11 + d, 10 + d, 9 + d, 8 + d,
                );
                let s0 = _mm256_shuffle_epi8(p0, shuf);
                let s1 = _mm256_shuffle_epi8(p1, shuf);
                let perm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
                let pd0 = _mm256_permutevar8x32_epi32(s0, perm);
                let pd1 = _mm256_permutevar8x32_epi32(s1, perm);
                (
                    _mm256_permute2x128_si256(pd0, pd1, 0x20),
                    _mm256_permute2x128_si256(pd0, pd1, 0x31),
                )
            }
        }
    }

    const fn seg_mask(k2: usize, g: usize, h: usize, ch: usize, seg: usize) -> ([i8; 16], bool) {
        let tb = 16 * k2;
        let mut m = [-1i8; 16];
        let mut used = false;
        let mut i = 0;
        while i < 4 {
            let l = ch * 4 + i;
            let c = h * 8 + l;
            let p0 = 32 * (c & 7) + 8 * g + 4 * (c >> 3);
            let eb = (hend_c(k2, p0 + 3) - 1) / 8;
            let mut b = 0;
            while b < 4 {
                let idx = (eb + tb - b) % tb;
                if idx / 16 == seg {
                    m[4 * i + b] = (idx % 16) as i8;
                    used = true;
                }
                b += 1;
            }
            i += 1;
        }
        (m, used)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn m128_mask<const K2: usize, const G: usize, const H: usize, const CH: usize, const SEG: usize>() -> __m128i {
        unsafe {
            _mm_loadu_si128(const { &seg_mask(K2, G, H, CH, SEG).0 }.as_ptr() as *const __m128i)
        }
    }

    /// Hoists whole-tile 128-bit XMM loads (`K2` loads total per tile) and runs
    /// compile-time pruned `vpshufb`/`vpor` directly on those registers, avoiding
    /// both wraparound branches and any read past `16 * K2` bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_d_from_segs<const K2: usize, const G: usize, const H: usize>(segs: &[__m128i; 8]) -> __m256i {
        unsafe {
            macro_rules! build_ch {
                ($ch:expr) => {{
                    let mut acc = _mm_setzero_si128();
                    macro_rules! try_seg {
                        ($s:expr, $has_any:ident) => {
                            if $s < K2 && const { seg_mask(K2, G, H, $ch, $s).1 } {
                                let p = _mm_shuffle_epi8(segs[$s], m128_mask::<K2, G, H, $ch, $s>());
                                acc = if $has_any { _mm_or_si128(acc, p) } else { p };
                                $has_any = true;
                            }
                        };
                    }
                    let mut _has_any = false;
                    try_seg!(0, _has_any);
                    try_seg!(1, _has_any);
                    try_seg!(2, _has_any);
                    try_seg!(3, _has_any);
                    try_seg!(4, _has_any);
                    try_seg!(5, _has_any);
                    try_seg!(6, _has_any);
                    try_seg!(7, _has_any);
                    let _ = _has_any;
                    acc
                }};
            }
            let lo = build_ch!(0);
            let hi = build_ch!(1);
            _mm256_set_m128i(hi, lo)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_tile_segs<const K2: usize>(t: *const u8) -> [__m128i; 8] {
        unsafe {
            let z = _mm_setzero_si128();
            [
                if 0 < K2 { _mm_loadu_si128(t as *const __m128i) } else { z },
                if 1 < K2 { _mm_loadu_si128(t.add(16) as *const __m128i) } else { z },
                if 2 < K2 { _mm_loadu_si128(t.add(32) as *const __m128i) } else { z },
                if 3 < K2 { _mm_loadu_si128(t.add(48) as *const __m128i) } else { z },
                if 4 < K2 { _mm_loadu_si128(t.add(64) as *const __m128i) } else { z },
                if 5 < K2 { _mm_loadu_si128(t.add(80) as *const __m128i) } else { z },
                if 6 < K2 { _mm_loadu_si128(t.add(96) as *const __m128i) } else { z },
                if 7 < K2 { _mm_loadu_si128(t.add(112) as *const __m128i) } else { z },
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_d_pair_segs<const K2: usize, const G: usize>(segs: &[__m128i; 8]) -> (__m256i, __m256i) {
        unsafe {
            let (_, delta, _, _) = params(K2, G);
            let d0 = load_d_from_segs::<K2, G, 0>(segs);
            let d1 = if delta == 0 { d0 } else { load_d_from_segs::<K2, G, 1>(segs) };
            (d0, d1)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn shr_const(d: __m256i, sh: i32) -> __m256i {
        match sh {
            0 => d,
            1 => _mm256_srli_epi32::<1>(d),
            2 => _mm256_srli_epi32::<2>(d),
            3 => _mm256_srli_epi32::<3>(d),
            4 => _mm256_srli_epi32::<4>(d),
            5 => _mm256_srli_epi32::<5>(d),
            6 => _mm256_srli_epi32::<6>(d),
            7 => _mm256_srli_epi32::<7>(d),
            8 => _mm256_srli_epi32::<8>(d),
            9 => _mm256_srli_epi32::<9>(d),
            10 => _mm256_srli_epi32::<10>(d),
            11 => _mm256_srli_epi32::<11>(d),
            12 => _mm256_srli_epi32::<12>(d),
            13 => _mm256_srli_epi32::<13>(d),
            14 => _mm256_srli_epi32::<14>(d),
            _ => unreachable!(),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn step_unpacked_pair<const N: usize, const K2: usize, const G: usize>(
        segs: &[__m128i; 8],
        kb: usize,
        x: &[*const i32; N],
        mask16: __m256i,
        mul: __m256i,
        acc0: &mut [__m256i; N],
        acc1: &mut [__m256i; N],
    ) {
        unsafe {
            let (_, _, sh0, sh1) = params(K2, G);
            let (d0, d1) = load_d_pair_segs::<K2, G>(segs);
            macro_rules! win {
                ($i:expr) => {{
                    let w0 = _mm256_and_si256(shr_const(d0, sh0[$i]), mask16);
                    let w1 = _mm256_and_si256(shr_const(d1, sh1[$i]), mask16);
                    let p0 = _mm256_mullo_epi32(w0, mul);
                    let p1 = _mm256_mullo_epi32(w1, mul);
                    let r = 2 * G + ($i & 1) + 8 * ($i >> 1);
                    for j in 0..N {
                        let qv = _mm256_set1_epi32(*x[j].add(16 * kb + r));
                        acc0[j] = _mm256_dpbusd_avx_epi32(acc0[j], p0, qv);
                        acc1[j] = _mm256_dpbusd_avx_epi32(acc1[j], p1, qv);
                    }
                }};
            }
            win!(0);
            win!(1);
            win!(2);
            win!(3);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn step_unpacked_pair_dual<const N: usize, const K2: usize, const G: usize>(
        segs: &[__m128i; 8],
        kb: usize,
        x: &[*const i32; N],
        mask16: __m256i,
        mul: __m256i,
        acc0a: &mut [__m256i; N],
        acc0b: &mut [__m256i; N],
        acc1a: &mut [__m256i; N],
        acc1b: &mut [__m256i; N],
    ) {
        unsafe {
            let (_, _, sh0, sh1) = params(K2, G);
            let (d0, d1) = load_d_pair_segs::<K2, G>(segs);
            macro_rules! win {
                ($i:expr, $a0:ident, $a1:ident) => {{
                    let w0 = _mm256_and_si256(shr_const(d0, sh0[$i]), mask16);
                    let w1 = _mm256_and_si256(shr_const(d1, sh1[$i]), mask16);
                    let p0 = _mm256_mullo_epi32(w0, mul);
                    let p1 = _mm256_mullo_epi32(w1, mul);
                    let r = 2 * G + ($i & 1) + 8 * ($i >> 1);
                    for j in 0..N {
                        let qv = _mm256_set1_epi32(*x[j].add(16 * kb + r));
                        $a0[j] = _mm256_dpbusd_avx_epi32($a0[j], p0, qv);
                        $a1[j] = _mm256_dpbusd_avx_epi32($a1[j], p1, qv);
                    }
                }};
            }
            win!(0, acc0a, acc1a);
            win!(1, acc0b, acc1b);
            win!(2, acc0a, acc1a);
            win!(3, acc0b, acc1b);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn step_packed_half<const N: usize, const K2: usize, const G: usize, const H: usize>(
        segs: &[__m128i; 8],
        kb: usize,
        x: &[*const i32; N],
        mask16: __m256i,
        mul: __m256i,
        ones: __m256i,
        acc: &mut [__m256i; N],
    ) {
        unsafe {
            let (_, _, sh0, sh1) = params(K2, G);
            let sh = if H == 0 { sh0 } else { sh1 };
            let d = load_d_from_segs::<K2, G, H>(segs);
            macro_rules! pair {
                ($p:expr) => {{
                    let wa = _mm256_and_si256(shr_const(d, sh[2 * $p]), mask16);
                    let wb = _mm256_and_si256(shr_const(d, sh[2 * $p + 1]), mask16);
                    let pa = _mm256_mullo_epi32(wa, mul);
                    let pb = _mm256_mullo_epi32(wb, mul);
                    let pk = _mm256_dpbusd_avx_epi32(
                        _mm256_slli_epi32::<16>(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), pb, ones)),
                        pa,
                        ones,
                    );
                    for j in 0..N {
                        let qv = _mm256_set1_epi32(*x[j].add(8 * kb + G + 4 * $p));
                        acc[j] = _mm256_dpwssd_avx_epi32(acc[j], pk, qv);
                    }
                }};
            }
            pair!(0);
            pair!(1);
        }
    }

    const PACK_MIN: usize = 4;

    /// Unpacked path for `N = 1..3`: `N=1..2` use dual accumulators per half to break `vpdpbusd` latency chains.
    #[inline]
    #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_n_small<const N: usize, const K2: usize>(m: &[u8], k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            let (kt, tb) = (k / 16, 16 * K2);
            let mask16 = _mm256_set1_epi32(0xFFFF);
            let mul = _mm256_set1_epi32(t16::MUL1 as i32);
            let x: [*const i32; N] = std::array::from_fn(|i| acts[i].x1.as_ptr());
            let cb = _mm256_set1_ps(C_B);
            for nb in nb0..nb1 {
                let mut f = [[_mm256_setzero_ps(); 2]; N];
                if g0 > 0 {
                    for i in 0..N {
                        let op = outs[i].as_ptr().add((nb - nb0) * 16);
                        f[i][0] = _mm256_loadu_ps(op);
                        f[i][1] = _mm256_loadu_ps(op.add(8));
                    }
                }
                let col = m.as_ptr().add(nb * kt * tb);
                for gr in g0..g1 {
                    let (acc0, acc1) = if N <= 2 {
                        let mut acc0a = [_mm256_setzero_si256(); N];
                        let mut acc0b = [_mm256_setzero_si256(); N];
                        let mut acc1a = [_mm256_setzero_si256(); N];
                        let mut acc1b = [_mm256_setzero_si256(); N];
                        for kb in 16 * gr..16 * gr + 16 {
                            let segs = load_tile_segs::<K2>(col.add(kb * tb));
                            step_unpacked_pair_dual::<N, K2, 0>(&segs, kb, &x, mask16, mul, &mut acc0a, &mut acc0b, &mut acc1a, &mut acc1b);
                            step_unpacked_pair_dual::<N, K2, 1>(&segs, kb, &x, mask16, mul, &mut acc0a, &mut acc0b, &mut acc1a, &mut acc1b);
                            step_unpacked_pair_dual::<N, K2, 2>(&segs, kb, &x, mask16, mul, &mut acc0a, &mut acc0b, &mut acc1a, &mut acc1b);
                            step_unpacked_pair_dual::<N, K2, 3>(&segs, kb, &x, mask16, mul, &mut acc0a, &mut acc0b, &mut acc1a, &mut acc1b);
                        }
                        let a0: [__m256i; N] = std::array::from_fn(|j| _mm256_add_epi32(acc0a[j], acc0b[j]));
                        let a1: [__m256i; N] = std::array::from_fn(|j| _mm256_add_epi32(acc1a[j], acc1b[j]));
                        (a0, a1)
                    } else {
                        let mut acc0 = [_mm256_setzero_si256(); N];
                        let mut acc1 = [_mm256_setzero_si256(); N];
                        for kb in 16 * gr..16 * gr + 16 {
                            let segs = load_tile_segs::<K2>(col.add(kb * tb));
                            step_unpacked_pair::<N, K2, 0>(&segs, kb, &x, mask16, mul, &mut acc0, &mut acc1);
                            step_unpacked_pair::<N, K2, 1>(&segs, kb, &x, mask16, mul, &mut acc0, &mut acc1);
                            step_unpacked_pair::<N, K2, 2>(&segs, kb, &x, mask16, mul, &mut acc0, &mut acc1);
                            step_unpacked_pair::<N, K2, 3>(&segs, kb, &x, mask16, mul, &mut acc0, &mut acc1);
                        }
                        (acc0, acc1)
                    };
                    for j in 0..N {
                        let s = *acts[j].s.get_unchecked(gr);
                        let off = _mm256_set1_epi32(510 * s);
                        let c1s = _mm256_set1_ps(C_1 * s as f32);
                        let dd = _mm256_set1_ps(*acts[j].d.get_unchecked(gr));
                        f[j][0] = _mm256_fmadd_ps(dd, _mm256_fmsub_ps(cb, _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0[j], off)), c1s), f[j][0]);
                        f[j][1] = _mm256_fmadd_ps(dd, _mm256_fmsub_ps(cb, _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1[j], off)), c1s), f[j][1]);
                    }
                }
                for i in 0..N {
                    let op = outs[i].as_mut_ptr().add((nb - nb0) * 16);
                    _mm256_storeu_ps(op, f[i][0]);
                    _mm256_storeu_ps(op.add(8), f[i][1]);
                }
            }
        }
    }

    /// Packed path for `N = 4..8`: runs half 0 then half 1 over each L1D-resident 16-tile group so
    /// only `N` accumulators are live at once (zero YMM register spills).
    #[inline]
    #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_n_packed<const N: usize, const K2: usize>(m: &[u8], k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            let (kt, tb) = (k / 16, 16 * K2);
            let mask16 = _mm256_set1_epi32(0xFFFF);
            let mul = _mm256_set1_epi32(t16::MUL1 as i32);
            let ones = _mm256_set1_epi32(0x0101_0101);
            let x: [*const i32; N] = std::array::from_fn(|i| acts[i].x2.as_ptr());
            let cb = _mm256_set1_ps(C_B);
            for nb in nb0..nb1 {
                let mut f0 = [_mm256_setzero_ps(); N];
                let mut f1 = [_mm256_setzero_ps(); N];
                if g0 > 0 {
                    for i in 0..N {
                        let op = outs[i].as_ptr().add((nb - nb0) * 16);
                        f0[i] = _mm256_loadu_ps(op);
                        f1[i] = _mm256_loadu_ps(op.add(8));
                    }
                }
                let col = m.as_ptr().add(nb * kt * tb);
                for gr in g0..g1 {
                    let mut acc0 = [_mm256_setzero_si256(); N];
                    for kb in 16 * gr..16 * gr + 16 {
                        let segs = load_tile_segs::<K2>(col.add(kb * tb));
                        step_packed_half::<N, K2, 0, 0>(&segs, kb, &x, mask16, mul, ones, &mut acc0);
                        step_packed_half::<N, K2, 1, 0>(&segs, kb, &x, mask16, mul, ones, &mut acc0);
                        step_packed_half::<N, K2, 2, 0>(&segs, kb, &x, mask16, mul, ones, &mut acc0);
                        step_packed_half::<N, K2, 3, 0>(&segs, kb, &x, mask16, mul, ones, &mut acc0);
                    }
                    for j in 0..N {
                        let s = *acts[j].s.get_unchecked(gr);
                        let off = _mm256_set1_epi32(510 * s);
                        let c1s = _mm256_set1_ps(C_1 * s as f32);
                        let dd = _mm256_set1_ps(*acts[j].d.get_unchecked(gr));
                        f0[j] = _mm256_fmadd_ps(dd, _mm256_fmsub_ps(cb, _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0[j], off)), c1s), f0[j]);
                    }
                    let mut acc1 = [_mm256_setzero_si256(); N];
                    for kb in 16 * gr..16 * gr + 16 {
                        let segs = load_tile_segs::<K2>(col.add(kb * tb));
                        step_packed_half::<N, K2, 0, 1>(&segs, kb, &x, mask16, mul, ones, &mut acc1);
                        step_packed_half::<N, K2, 1, 1>(&segs, kb, &x, mask16, mul, ones, &mut acc1);
                        step_packed_half::<N, K2, 2, 1>(&segs, kb, &x, mask16, mul, ones, &mut acc1);
                        step_packed_half::<N, K2, 3, 1>(&segs, kb, &x, mask16, mul, ones, &mut acc1);
                    }
                    for j in 0..N {
                        let s = *acts[j].s.get_unchecked(gr);
                        let off = _mm256_set1_epi32(510 * s);
                        let c1s = _mm256_set1_ps(C_1 * s as f32);
                        let dd = _mm256_set1_ps(*acts[j].d.get_unchecked(gr));
                        f1[j] = _mm256_fmadd_ps(dd, _mm256_fmsub_ps(cb, _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1[j], off)), c1s), f1[j]);
                    }
                }
                for i in 0..N {
                    let op = outs[i].as_mut_ptr().add((nb - nb0) * 16);
                    _mm256_storeu_ps(op, f0[i]);
                    _mm256_storeu_ps(op.add(8), f1[i]);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_n<const N: usize, const K2: usize>(m: &[u8], k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            if N >= PACK_MIN {
                gemv_n_packed::<N, K2>(m, k, acts, nb0, nb1, outs, g0, g1);
            } else {
                gemv_n_small::<N, K2>(m, k, acts, nb0, nb1, outs, g0, g1);
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_nk<const N: usize>(m: &[u8], k2: usize, k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            match k2 {
                3 => gemv_n::<N, 3>(m, k, acts, nb0, nb1, outs, g0, g1),
                4 => gemv_n::<N, 4>(m, k, acts, nb0, nb1, outs, g0, g1),
                5 => gemv_n::<N, 5>(m, k, acts, nb0, nb1, outs, g0, g1),
                6 => gemv_n::<N, 6>(m, k, acts, nb0, nb1, outs, g0, g1),
                8 => gemv_n::<N, 8>(m, k, acts, nb0, nb1, outs, g0, g1),
                _ => unreachable!("m1k: unsupported k2={k2}"),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &[f32]) {
        assert!(((3..=6).contains(&k2) || k2 == 8) && m.len() >= t16::trellis_bytes(k2, k, n) + 16 && nb0 < nb1 && nb1 <= n / 16);
        assert!(a.x1.len() >= k && a.x2.len() >= k / 2 && a.d.len() >= k / 256 && a.s.len() >= k / 256 && out.len() >= 16 * (nb1 - nb0));
    }

    #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
        unsafe {
            check(m, k2, k, n, a, nb0, nb1, out);
            gemv_nk::<1>(m, k2, k, &[a], nb0, nb1, &mut [out], g0, g1)
        }
    }

    #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv_multi(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            assert_eq!(acts.len(), outs.len());
            for (a, o) in acts.iter().zip(outs.iter()) {
                check(m, k2, k, n, a, nb0, nb1, o);
            }
            let mut i = 0;
            while i < acts.len() {
                let (a, o) = (&acts[i..], &mut outs[i..]);
                i += match a.len() {
                    1 => { gemv_nk::<1>(m, k2, k, a, nb0, nb1, o, g0, g1); 1 }
                    2 => { gemv_nk::<2>(m, k2, k, a, nb0, nb1, o, g0, g1); 2 }
                    3 => { gemv_nk::<3>(m, k2, k, a, nb0, nb1, o, g0, g1); 3 }
                    4 => { gemv_nk::<4>(m, k2, k, a, nb0, nb1, o, g0, g1); 4 }
                    5 => { gemv_nk::<5>(m, k2, k, a, nb0, nb1, o, g0, g1); 5 }
                    6 => { gemv_nk::<6>(m, k2, k, a, nb0, nb1, o, g0, g1); 6 }
                    7 => { gemv_nk::<7>(m, k2, k, a, nb0, nb1, o, g0, g1); 7 }
                    _ => { gemv_nk::<8>(m, k2, k, a, nb0, nb1, o, g0, g1); 8 }
                };
            }
        }
    }
}

/// EXL3 mul1 on plain AVX2 (no VNNI), laid out for Zen 2, where only one of the four vector pipes multiplies (`vpmaddubsw`
/// and `vpsadbw` too), one shifts, and lane-crossing and per-lane shifts take two cycles. Two windows of a tile row share a
/// dword's 16-bit halves, W = [w, w'], and the state's product with MUL1 is taken on 16-bit multiplies: its low half
/// L = lo(W m0), its high half H = hi(W m0) + lo(W m1) (mod 2^16). The four bytes of L and H are summed with masks, byte
/// shuffles and adds to [B, B'] (<= 1,020), and one vpmaddwd with the pair [q, q'] (`Act::x2`) adds q B + q' B'. Every step
/// is exact, so the integers are the other kernels'.
///
/// A tile is loaded as 16-byte pieces that hold two of its eight lanes (one at K = 3): one in-lane shuffle a register
/// then gives both halves' dwords. The columns stay in that order (`in_order` restores theirs once per 256 inputs).
#[cfg(target_arch = "x86_64")]
mod ymm {
    use super::ymmv::{load_d_pair, params};
    use super::*;
    use std::arch::x86_64::*;

    struct K {
        m0: __m256i,
        m1: __m256i,
        lo: __m256i,
        hi: __m256i,
    }

    /// [B(window with shift `sa`), B(window with shift `sb`)] of each dword of `d` (0 <= sa, sb <= 16)
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sums(d: __m256i, sa: i32, sb: i32, c: &K) -> __m256i {
        let w = _mm256_blend_epi16::<0xAA>(_mm256_srl_epi32(d, _mm_cvtsi32_si128(sa)), _mm256_sll_epi32(d, _mm_cvtsi32_si128(16 - sb)));
        let l = _mm256_mullo_epi16(w, c.m0);
        let h = _mm256_add_epi16(_mm256_mulhi_epu16(w, c.m0), _mm256_mullo_epi16(w, c.m1));
        let even = _mm256_add_epi16(_mm256_and_si256(l, c.lo), _mm256_and_si256(h, c.lo));
        let odd = _mm256_add_epi16(_mm256_shuffle_epi8(l, c.hi), _mm256_shuffle_epi8(h, c.hi));
        _mm256_add_epi16(even, odd)
    }

    /// the byte offset of quad `g`'s pieces from their first lane's bytes
    const fn piece(k2: usize, g: usize) -> isize {
        match (k2, g) {
            (3, _) | (4, 0..=2) | (5, 0) | (6, _) => -2,
            (4, _) | (5, 1) => 0,
            (5, 2) => 3,
            _ => 4,
        }
    }

    /// the shuffle that takes quad `g`'s dwords (big-endian) out of a piece: lanes 0 and 1 as [d0 d1 | d0' d1'], or with
    /// one lane a piece [d0 _ d1 _] (`odd`: [_ d0 _ d1]). Bytes outside the piece are zeroed; no window reads them.
    const fn shuffle(k2: usize, g: usize, odd: bool) -> [u8; 32] {
        let (base, delta, s0, s1) = params(k2, g);
        let mut m = [0x80u8; 32];
        // (k2 = 8 loads through ymmv's load_d_pair)
        let mut i = if k2 == 8 { 4 } else { 0 };
        while i < 4 {
            let (lane, half, at) = if k2 == 6 { (0, i, 2 * i + odd as usize) } else { (i / 2, i % 2, i) };
            if half < 2 {
                let sh = if half == 0 { s0 } else { s1 };
                let from = base + (half * delta + lane * 2 * k2) as isize - piece(k2, g);
                let mut b = 0;
                while b < 4 {
                    // byte `b` of the dword is stream byte from + 3 - b and holds bits 8 b .. 8 b + 8
                    let src = from + 3 - b as isize;
                    if src >= 0 && src < 16 {
                        m[4 * at + b] = src as u8;
                        m[16 + 4 * at + b] = src as u8;
                    } else {
                        assert!(8 * b as i32 >= sh[0] + 16 || 8 * b as i32 + 8 <= sh[3]);
                    }
                    b += 1;
                }
            }
            i += 1;
        }
        m
    }

    struct Quad<const K2: usize, const G: usize>;
    impl<const K2: usize, const G: usize> Quad<K2, G> {
        const SHUF: [u8; 32] = shuffle(K2, G, false);
        const SHUF_ODD: [u8; 32] = shuffle(K2, G, true);
        const SH: ([i32; 4], [i32; 4]) = {
            let (_, _, s0, s1) = params(K2, G);
            (s0, s1)
        };
    }

    /// pieces at bytes `a` and `b` of the tile (`a` = -2 wraps to the tile's end)
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pieces<const K2: usize>(t: *const u8, a: isize, b: isize) -> __m256i {
        unsafe {
            let lo = if a < 0 {
                _mm_alignr_epi8::<14>(_mm_loadu_si128(t as *const __m128i), _mm_loadu_si128(t.add(16 * K2 - 16) as *const __m128i))
            } else {
                _mm_loadu_si128(t.offset(a) as *const __m128i)
            };
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), _mm_loadu_si128(t.offset(b) as *const __m128i))
        }
    }

    /// a tile's registers: K 1.5 one pair, K 2 a pair per piece offset, K 2.5 none (each quad loads its own), K 3 four
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn tile<const K2: usize>(t: *const u8) -> [__m256i; 4] {
        unsafe {
            let z = _mm256_setzero_si256();
            match K2 {
                3 => [pieces::<K2>(t, -2, 10), pieces::<K2>(t, 22, 34), z, z],
                4 => [
                    pieces::<K2>(t, -2, 14),
                    _mm256_loadu_si256(t.add(30) as *const __m256i),
                    _mm256_loadu_si256(t as *const __m256i),
                    _mm256_loadu_si256(t.add(32) as *const __m256i),
                ],
                6 => [pieces::<K2>(t, -2, 46), pieces::<K2>(t, 10, 58), pieces::<K2>(t, 22, 70), pieces::<K2>(t, 34, 82)],
                _ => [z; 4],
            }
        }
    }

    /// quad `G`'s dwords in two registers (columns 0..8 and 8..16 in `in_order`'s order)
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dwords<const K2: usize, const G: usize>(t: *const u8, v: &[__m256i; 4]) -> (__m256i, __m256i) {
        unsafe {
            if K2 == 8 {
                return load_d_pair::<K2, G>(t);
            }
            let shuf = _mm256_loadu_si256(const { &Quad::<K2, G>::SHUF }.as_ptr() as *const __m256i);
            if K2 == 6 {
                let odd = _mm256_loadu_si256(const { &Quad::<K2, G>::SHUF_ODD }.as_ptr() as *const __m256i);
                let a = _mm256_blend_epi32::<0xAA>(_mm256_shuffle_epi8(v[0], shuf), _mm256_shuffle_epi8(v[1], odd));
                let b = _mm256_blend_epi32::<0xAA>(_mm256_shuffle_epi8(v[2], shuf), _mm256_shuffle_epi8(v[3], odd));
                return (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
            }
            let (a, b) = match K2 {
                3 => (v[0], v[1]),
                4 => if G < 3 { (v[0], v[1]) } else { (v[2], v[3]) },
                _ => {
                    let o = const { piece(K2, G) };
                    (pieces::<K2>(t, o, o + 20), pieces::<K2>(t, o + 40, o + 60))
                }
            };
            let (a, b) = (_mm256_shuffle_epi8(a, shuf), _mm256_shuffle_epi8(b, shuf));
            if K2 == 4 {
                return (a, b);
            }
            split(a, b)
        }
    }

    /// the even and the odd dwords of a and b
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn split(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
        let (a, b) = (_mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
        (_mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b)), _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(a, b)))
    }

    /// two accumulators in `dwords`' column order -> columns 0..8 and 8..16
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn in_order<const K2: usize>(a: [__m256i; 2]) -> [__m256i; 2] {
        unsafe {
            let (a0, a1) = if K2 == 4 { split(a[0], a[1]) } else { (a[0], a[1]) };
            if K2 >= 6 { [a0, a1] } else { [_mm256_permute4x64_epi64::<0xD8>(a0), _mm256_permute4x64_epi64::<0xD8>(a1)] }
        }
    }

    /// quad `G`'s byte sums: the two registers of `dwords` for pair word G, then for G + 4
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn quad<const K2: usize, const G: usize>(t: *const u8, v: &[__m256i; 4], c: &K) -> [__m256i; 4] {
        unsafe {
            const { assert!(K2 != 4 || Quad::<4, 0>::SH.0[0] == Quad::<4, 0>::SH.1[0]) };
            let (d0, d1) = dwords::<K2, G>(t, v);
            let (s0, s1) = const { Quad::<K2, G>::SH };
            [sums(d0, s0[0], s0[1], c), sums(d1, s1[0], s1[1], c), sums(d0, s0[2], s0[3], c), sums(d1, s1[2], s1[3], c)]
        }
    }

    /// tokens from which a group's byte sums are first decoded to a buffer (8 KiB) and then taken once per token
    const BUF_MIN: usize = 3;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn group<const N: usize, const K2: usize>(col: *const u8, gr: usize, x: &[*const i32; N], c: &K) -> [[__m256i; 2]; N] {
        unsafe {
            let mut acc = [[_mm256_setzero_si256(); 2]; N];
            for kb in 16 * gr..16 * gr + 16 {
                let t = col.add(kb * 16 * K2);
                let v = tile::<K2>(t);
                macro_rules! q {
                    ($g:literal) => {{
                        let b = quad::<K2, $g>(t, &v, c);
                        for j in 0..N {
                            let x0 = _mm256_set1_epi32(*x[j].add(8 * kb + $g));
                            let x1 = _mm256_set1_epi32(*x[j].add(8 * kb + $g + 4));
                            acc[j][0] = _mm256_add_epi32(acc[j][0], _mm256_madd_epi16(b[0], x0));
                            acc[j][1] = _mm256_add_epi32(acc[j][1], _mm256_madd_epi16(b[1], x0));
                            acc[j][0] = _mm256_add_epi32(acc[j][0], _mm256_madd_epi16(b[2], x1));
                            acc[j][1] = _mm256_add_epi32(acc[j][1], _mm256_madd_epi16(b[3], x1));
                        }
                    }};
                }
                q!(0);
                q!(1);
                q!(2);
                q!(3);
            }
            acc
        }
    }

    #[repr(align(32))]
    struct Buf([std::mem::MaybeUninit<[__m256i; 4]>; 64]);

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn group_buf<const N: usize, const K2: usize>(col: *const u8, gr: usize, x: &[*const i32; N], c: &K) -> [[__m256i; 2]; N] {
        unsafe {
            let mut buf = Buf([const { std::mem::MaybeUninit::uninit() }; 64]);
            for kb in 0..16 {
                let t = col.add((16 * gr + kb) * 16 * K2);
                let v = tile::<K2>(t);
                buf.0[4 * kb].write(quad::<K2, 0>(t, &v, c));
                buf.0[4 * kb + 1].write(quad::<K2, 1>(t, &v, c));
                buf.0[4 * kb + 2].write(quad::<K2, 2>(t, &v, c));
                buf.0[4 * kb + 3].write(quad::<K2, 3>(t, &v, c));
            }
            let b = buf.0.as_ptr() as *const [__m256i; 4];
            let mut acc = [[_mm256_setzero_si256(); 2]; N];
            for j in 0..N {
                let xj = x[j].add(128 * gr);
                let mut a = [_mm256_setzero_si256(); 2];
                for i in 0..64 {
                    let (b, at) = (&*b.add(i), 8 * (i / 4) + i % 4);
                    let x0 = _mm256_set1_epi32(*xj.add(at));
                    let x1 = _mm256_set1_epi32(*xj.add(at + 4));
                    a[0] = _mm256_add_epi32(a[0], _mm256_madd_epi16(x0, b[0]));
                    a[1] = _mm256_add_epi32(a[1], _mm256_madd_epi16(x0, b[1]));
                    a[0] = _mm256_add_epi32(a[0], _mm256_madd_epi16(x1, b[2]));
                    a[1] = _mm256_add_epi32(a[1], _mm256_madd_epi16(x1, b[3]));
                }
                acc[j] = a;
            }
            acc
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_n<const N: usize, const K2: usize>(m: &[u8], k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            // hidden from the compiler, which would make the shuffle a vpsrlw and crowd Zen 2's one shift pipe
            let mut hi = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, -1, 3, -1, 5, -1, 7, -1, 9, -1, 11, -1, 13, -1, 15, -1));
            std::arch::asm!("/* {0} */", inout(ymm_reg) hi, options(pure, nomem, nostack, preserves_flags));
            let c = K {
                m0: _mm256_set1_epi16(t16::MUL1 as u16 as i16),
                m1: _mm256_set1_epi16((t16::MUL1 >> 16) as u16 as i16),
                lo: _mm256_set1_epi16(0xFF),
                hi,
            };
            let x: [*const i32; N] = std::array::from_fn(|i| acts[i].x2.as_ptr());
            let cb = _mm256_set1_ps(C_B);
            for nb in nb0..nb1 {
                let mut f = [[_mm256_setzero_ps(); 2]; N];
                if g0 > 0 {
                    for i in 0..N {
                        let op = outs[i].as_ptr().add((nb - nb0) * 16);
                        f[i] = [_mm256_loadu_ps(op), _mm256_loadu_ps(op.add(8))];
                    }
                }
                let col = m.as_ptr().add(nb * (k / 16) * 16 * K2);
                for gr in g0..g1 {
                    let acc = if N < BUF_MIN { group::<N, K2>(col, gr, &x, &c) } else { group_buf::<N, K2>(col, gr, &x, &c) };
                    for j in 0..N {
                        let s = *acts[j].s.get_unchecked(gr);
                        let off = _mm256_set1_epi32(510 * s);
                        let c1s = _mm256_set1_ps(C_1 * s as f32);
                        let dd = _mm256_set1_ps(*acts[j].d.get_unchecked(gr));
                        let a = in_order::<K2>(acc[j]);
                        for h in 0..2 {
                            f[j][h] = _mm256_fmadd_ps(dd, _mm256_fmsub_ps(cb, _mm256_cvtepi32_ps(_mm256_sub_epi32(a[h], off)), c1s), f[j][h]);
                        }
                    }
                }
                for i in 0..N {
                    let op = outs[i].as_mut_ptr().add((nb - nb0) * 16);
                    _mm256_storeu_ps(op, f[i][0]);
                    _mm256_storeu_ps(op.add(8), f[i][1]);
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_nk<const N: usize>(m: &[u8], k2: usize, k: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            match k2 {
                3 => gemv_n::<N, 3>(m, k, acts, nb0, nb1, outs, g0, g1),
                4 => gemv_n::<N, 4>(m, k, acts, nb0, nb1, outs, g0, g1),
                5 => gemv_n::<N, 5>(m, k, acts, nb0, nb1, outs, g0, g1),
                6 => gemv_n::<N, 6>(m, k, acts, nb0, nb1, outs, g0, g1),
                8 => gemv_n::<N, 8>(m, k, acts, nb0, nb1, outs, g0, g1),
                _ => unreachable!("m1k: unsupported k2={k2}"),
            }
        }
    }

    /// up to 8 tokens per decode of a tile
    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv_multi(m: &[u8], k2: usize, k: usize, n: usize, acts: &[&Act], nb0: usize, nb1: usize, outs: &mut [&mut [f32]], g0: usize, g1: usize) {
        unsafe {
            assert_eq!(acts.len(), outs.len());
            assert!(((3..=6).contains(&k2) || k2 == 8) && m.len() >= t16::trellis_bytes(k2, k, n) + 16 && nb0 < nb1 && nb1 <= n / 16);
            for (a, o) in acts.iter().zip(outs.iter()) {
                assert!(a.x2.len() >= k / 2 && a.d.len() >= k / 256 && a.s.len() >= k / 256 && o.len() >= 16 * (nb1 - nb0));
            }
            let mut i = 0;
            while i < acts.len() {
                let (a, o) = (&acts[i..], &mut outs[i..]);
                let n = a.len().min(8);
                match n {
                    1 => gemv_nk::<1>(m, k2, k, a, nb0, nb1, o, g0, g1),
                    2 => gemv_nk::<2>(m, k2, k, a, nb0, nb1, o, g0, g1),
                    3 => gemv_nk::<3>(m, k2, k, a, nb0, nb1, o, g0, g1),
                    4 => gemv_nk::<4>(m, k2, k, a, nb0, nb1, o, g0, g1),
                    5 => gemv_nk::<5>(m, k2, k, a, nb0, nb1, o, g0, g1),
                    6 => gemv_nk::<6>(m, k2, k, a, nb0, nb1, o, g0, g1),
                    7 => gemv_nk::<7>(m, k2, k, a, nb0, nb1, o, g0, g1),
                    _ => gemv_nk::<8>(m, k2, k, a, nb0, nb1, o, g0, g1),
                }
                i += n;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::t16k::post_block;
    use half::f16;

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// a random matrix (random trellis bits, suh / svh +-0.01..0.03) and `nt` prepared activations
    fn case(k2: usize, k: usize, n: usize, nt: usize, seed: &mut u64) -> (Vec<u8>, Vec<Vec<f32>>, Vec<Act>) {
        let ty = t16::m1_ty_for_k2(k2).unwrap();
        let mut m: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| rng(seed) as u8).collect();
        let tb = t16::trellis_bytes(k2, k, n);
        for c in m[tb..].chunks_exact_mut(2) {
            let v = 0.02 * (0.5 + (rng(seed) % 1000) as f32 / 1000.0) * if rng(seed) % 2 == 0 { 1.0 } else { -1.0 };
            c.copy_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        let suh = super::super::t16k::scales(&m, k2, k, n).0.to_vec();
        let xs: Vec<Vec<f32>> = (0..nt).map(|_| (0..k).map(|_| (rng(seed) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let acts = xs
            .iter()
            .map(|x| {
                let mut a = Act::default();
                prep(x, &suh, k, &mut a);
                a
            })
            .collect();
        (m, xs, acts)
    }

    /// the scalar decode is the exact affine GEMV: per 256-group d * sum_i q_i (887 (B - 510) - 238) / 2^17 in f64,
    /// summed over groups, within the f32 epilogue's rounding (1e-6 of the terms' magnitude); and with the output
    /// Hadamard and svh it is t16::forward (exllamav3's fp16 weights, f32 x) up to the int8 activations
    #[test]
    fn scalar_is_the_exact_affine_gemv() {
        let mut seed = 0x6a09_e667_f3bc_c908u64;
        for (k2, k, n) in [(3usize, 512usize, 256usize), (4, 768, 128), (5, 256, 384), (6, 512, 128), (8, 512, 128)] {
            let ty = t16::m1_ty_for_k2(k2).unwrap();
            let (m, xs, acts) = case(k2, k, n, 1, &mut seed);
            let a = &acts[0];
            let mut y = vec![0f32; n];
            gemv_scalar(&m, k2, k, n, a, 0, n / 16, &mut y);
            let tb = t16::tile_bytes(k2);
            for j in 0..n {
                let (mut want, mut mag) = (0f64, 0f64);
                for gr in 0..k / 256 {
                    let (mut s, mut sm) = (0f64, 0f64);
                    for i in 256 * gr..256 * gr + 256 {
                        let tile = &m[((j / 16) * (k / 16) + i / 16) * tb..][..tb];
                        let b = t16::m1_bsum(t16::state(tile, k2, t16::m1_pos(i % 16, j % 16))) as f64;
                        let q = (a.x4[i / 2] >> (16 * (i % 2))) as i8 as f64;
                        let w = (887.0 * (b - 510.0) - 238.0) / 131072.0;
                        s += q * w;
                        sm += (q * w).abs();
                    }
                    want += a.d[gr] as f64 * s;
                    mag += a.d[gr] as f64 * sm;
                }
                assert!((y[j] as f64 - want).abs() <= 1e-6 * mag, "k2 {k2} output {j}: {} vs {want} (terms {mag})", y[j]);
            }
            let svh = super::super::t16k::scales(&m, k2, k, n).1;
            for o in (0..n).step_by(128) {
                post_block(&mut y[o..], svh, o);
            }
            let want = t16::forward(&m, ty, k, n, &xs[0]);
            let wr = (want.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
            let er = (want.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / n as f32).sqrt() / wr;
            assert!(er < 0.02, "k2 {k2}: vs t16::forward rel rms {er}");
        }
    }

    /// whatever isa() picked, gemv_multi over 1..=9 tokens, whole and split into two group ranges, on column ranges
    /// starting past 0, equals the scalar decode bit for bit (the AVX-512 VBMI kernel on CPUs that have it)
    #[test]
    fn kernels_match_scalar() {
        let mut seed = 0x3c6e_f372_fe94_f82bu64;
        println!("m1k kernel: AVX-512 VBMI {}, AVX-VNNI {}, AVX2 {}", simd(), simd_vnni(), simd_avx2());
        for (k2, k, n) in [(3usize, 512usize, 256usize), (4, 768, 128), (5, 256, 384), (6, 256, 384), (3, 2304, 64), (4, 512, 5120 / 16), (6, 2304, 64), (8, 2304, 64)] {
            let (m, _, acts) = case(k2, k, n, 9, &mut seed);
            for (nb0, nb1) in [(0, n / 16), (1, n / 16 - 1)] {
                let want: Vec<Vec<f32>> = acts
                    .iter()
                    .map(|a| {
                        let mut y = vec![0f32; 16 * (nb1 - nb0)];
                        gemv_scalar(&m, k2, k, n, a, nb0, nb1, &mut y);
                        y
                    })
                    .collect();
                for nt in 1..=9 {
                    let ar: Vec<&Act> = acts[..nt].iter().collect();
                    for g in 0..k / 256 {
                        let mut got = vec![vec![0f32; 16 * (nb1 - nb0)]; nt];
                        let mut or: Vec<&mut [f32]> = got.iter_mut().map(|v| &mut v[..]).collect();
                        if g == 0 {
                            gemv_multi(&m, k2, k, n, &ar, nb0, nb1, &mut or);
                        } else {
                            gemv_multi_groups(&m, k2, k, n, &ar, nb0, nb1, &mut or, 0, g);
                            gemv_multi_groups(&m, k2, k, n, &ar, nb0, nb1, &mut or, g, k / 256);
                        }
                        for i in 0..nt {
                            assert!(want[i].iter().zip(&got[i]).all(|(a, b)| a.to_bits() == b.to_bits()), "k2 {k2} cols {nb0}..{nb1} nt {nt} split {g} token {i}");
                        }
                    }
                    let mut one = vec![0f32; 16 * (nb1 - nb0)];
                    gemv(&m, k2, k, n, &acts[nt - 1], nb0, nb1, &mut one);
                    assert!(want[nt - 1].iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()), "k2 {k2} gemv token {}", nt - 1);
                }
            }
        }
    }

    #[test]
    fn prep_group_for_matches_legacy() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let k = 1024usize;
        let x: Vec<f32> = (0..k).map(|i| if i % 37 == 0 { 0.0 } else { ((next() & 0xffff) as f32 / 32768.0 - 1.0) * 3.5 }).collect();
        let suh: Vec<u8> = (0..k).flat_map(|_| half::f16::from_f32((next() & 0xffff) as f32 / 32768.0 - 1.0).to_le_bytes()).collect();
        let mut base = Act::default();
        prep(&x, &suh, k, &mut base);
        // LUMA_T16_MULTI=0 runs every token through gemv, which reads x1 only
        for (nt, chk_x1, chk_x2) in [(1usize, !simd_avx2(), simd_avx2()), (4, !multi() && !simd_avx2(), multi() || simd_avx2()), (9, !simd_avx2(), multi() || simd_avx2())] {
            let mut got = Act { x4: vec![0; k / 2], x1: vec![0; k], x2: vec![0; k / 2], d: vec![0.0; k / 256], s: vec![0; k / 256] };
            for gr in 0..k / 256 {
                prep_group_for(&x[256 * gr..], &suh, gr, &mut got, nt);
            }
            assert_eq!(got.s, base.s, "nt {nt} s mismatch");
            assert!(got.d.iter().zip(&base.d).all(|(a, b)| a.to_bits() == b.to_bits()), "nt {nt} d mismatch");
            if chk_x1 {
                assert_eq!(got.x1, base.x1, "nt {nt} x1 mismatch");
            }
            if chk_x2 {
                assert_eq!(got.x2, base.x2, "nt {nt} x2 mismatch");
            }
        }
    }
}
