#![cfg(feature = "cuda")]
//! LUMA_DSPARK's kernels (sm120a.cu's, or dspark_int4.cuh's on a GPU that is not compute capability 12.0) against the same
//! arithmetic on the CPU, on random weights: the products of MXFP4 and 2-bit matrices with activations cut into two columns
//! (MXFP4, or the digits of integers), the attention over the ring, the router and the picks.
use luma::gpu::*;

struct Rng(u64);
impl Rng {
    fn n(&mut self, m: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) % m
    }
    /// roughly normal, a tenth of the values far out
    fn f(&mut self) -> f32 {
        let u: f32 = (0..6).map(|_| self.n(1 << 16) as f32 / 65536.0 - 0.5).sum();
        if self.n(10) == 0 { 4.0 * u } else { u }
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f()).collect()
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.n(256) as u8).collect()
    }
}

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn ue8m0(b: u8) -> f32 {
    2f32.powi(b as i32 - 127)
}

/// nibbles (the first value low) and a scale per 32 values
fn mxfp4(q: &[u8], s: &[u8]) -> Vec<f32> {
    (0..2 * q.len()).map(|i| (q[i / 2] >> (4 * (i % 2)) & 15, s[i / 32])).map(|(c, s)| E2M1[c as usize & 7] * if c & 8 != 0 { -1.0 } else { 1.0 } * ue8m0(s)).collect()
}

/// a 2-bit matrix's bytes: 64 values in 16 bytes, the pairs and scales of its blocks of 32
fn two_bit(q: &[u8], s: &[u8]) -> Vec<f32> {
    const PAIRS: [[f32; 2]; 4] = [[1.0, 3.0], [1.5, 4.0], [1.0, 4.0], [2.0, 6.0]];
    (0..4 * q.len())
        .map(|i| {
            let (chunk, second, v) = (i / 64, i % 64 / 32, i % 32);
            let nib = q[chunk * 16 + v / 2] >> (4 * (v % 2));
            let (hi, neg) = if second == 0 { (nib & 1, nib >> 3 & 1) } else { (nib >> 1 & 1, nib >> 2 & 1) };
            let b = s[i / 32];
            PAIRS[b as usize >> 6][hi as usize] * if neg == 1 { -1.0 } else { 1.0 } * ue8m0((b & 63) + 64)
        })
        .collect()
}

/// [rows] = W [rows][k] x
fn mv(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| (a * b) as f64).sum::<f64>() as f32).collect()
}

fn near(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    let (d, n) = a.iter().zip(b).fold((0f64, 0f64), |(d, n), (a, b)| (d + ((a - b) as f64).powi(2), n + (*b as f64).powi(2)));
    assert!((d / n).sqrt() < tol as f64, "{what}: relative error {}", (d / n).sqrt());
}

struct Dev {
    g: Gpu,
    fp4: bool,
}

impl std::ops::Deref for Dev {
    type Target = Gpu;
    fn deref(&self) -> &Gpu {
        &self.g
    }
}

impl Dev {
    fn new() -> Dev {
        let g = Gpu::new(0).unwrap();
        let fp4 = g.kernel_120a("ds_gemv").unwrap().is_some();
        Dev { g, fp4 }
    }

    /// LUMA_DSPARK's kernel of this name on this GPU
    fn k(&self, name: &str) -> Kernel {
        self.g.kernel_120a(name).unwrap().unwrap_or_else(|| self.g.kernel(name).unwrap())
    }

    /// what rows `first` .. `first + n` of activations, [2][k] each in columns at q / s, hold
    fn held(&self, q: &Buf, s: &Buf, first: usize, n: usize, k: usize) -> Vec<Vec<f32>> {
        let nibbles = self.download::<u8>(q.ptr + (first * k) as u64, n * k).unwrap();
        let v = if self.fp4 {
            mxfp4(&nibbles, &self.download::<u8>(s.ptr + (first * k / 16) as u64, n * k / 16).unwrap())
        } else {
            // a block's first accumulator and scale; the second column's digits count 16
            let scales = self.download::<[u32; 2]>(s.ptr + (first * k / 16 * 8) as u64, n * k / 16).unwrap();
            let digit = |i: usize| ((nibbles[i / 2] >> (4 * (i % 2)) & 15) as i8) << 4 >> 4;
            for (b, x) in scales.iter().enumerate() {
                assert_eq!(x[0] as i32, 0x4b40_0000 - 16 * (0..32).map(|i| digit(32 * b + i) as i32).sum::<i32>(), "block {b}");
            }
            (0..2 * n * k).map(|i| digit(i) as f32 * if i / k % 2 == 1 { 32.0 } else { 2.0 } * f32::from_bits(scales[i / 32][1])).collect()
        };
        v.chunks_exact(2 * k).map(|c| (0..k).map(|i| c[i] + c[k + i]).collect()).collect()
    }
}

fn i(v: usize) -> Arg {
    Arg::I(v as i32)
}

#[test]
fn products() {
    let g = Dev::new();
    let [slices, gemv, gate_up, glu, down, add] = ["ds_slices", "ds_gemv", "ds_gate_up_dedup", "ds_glu", "ds_down_dedup", "ds_down_add"].map(|n| g.k(n));
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let (d, inter, t, experts) = (384usize, 256usize, 3usize, 5usize);
    let serial = if g.fp4 { vec![g.k("ds_gate_up"), g.k("ds_down")] } else { vec![] };
    if g.fp4 {
        for &k in [gemv, gate_up, down].iter().chain(&serial) {
            g.set_smem(k, 32 << 10).unwrap();
        }
    }
    let smem = |cols: usize, k: usize| if g.fp4 { (cols * (k / 8 + k / 128) * 4) as u32 } else { 0 };
    let (q, s) = (g.alloc_zeroed(1 << 20).unwrap(), g.alloc_zeroed(1 << 18).unwrap());
    // activations: what the two columns hold is close to them, and every product below is with that
    let x = r.vec(t * d);
    let xb = g.upload(&x).unwrap();
    let cut = |x: &Buf, k: usize| g.launch(slices, ((k as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(x.ptr), i(k), i(k), Arg::P(q.ptr), Arg::P(s.ptr)]).unwrap();
    cut(&xb, d);
    let xs = g.held(&q, &s, 0, t, d);
    near(&xs.concat(), &x, 0.03, "columns");
    // an MXFP4 matrix, whole and in two groups of rows with inputs of their own
    let (rows, y) = (2 * inter, g.alloc_zeroed(1 << 20).unwrap());
    for (k, of) in [(d, d), (d / 3, d)] {
        let groups = of / k;
        let rows = if groups == 1 { rows } else { 48 * groups };
        let (wq, ws) = (r.bytes(rows * k / 2), (0..rows * k / 32).map(|_| 120 + r.n(8) as u8).collect::<Vec<_>>());
        let w = mxfp4(&wq, &ws);
        let (wq, ws) = (g.upload(&wq).unwrap(), g.upload(&ws).unwrap());
        g.launch(gemv, (rows.div_ceil(16) as u32, 1, 1), 256, smem(2 * t, k), &[Arg::P(wq.ptr), Arg::P(ws.ptr), Arg::P(q.ptr), Arg::P(s.ptr), Arg::P(y.ptr), i(rows), i(k), i(t), i(of), i(rows + 7)]).unwrap();
        for (j, x) in xs.iter().enumerate() {
            let want: Vec<f32> = (0..groups).flat_map(|h| mv(&w[h * (rows / groups) * k..(h + 1) * (rows / groups) * k], &x[h * k..(h + 1) * k])).collect();
            near(&g.download::<f32>(y.ptr + (j * (rows + 7) * 4) as u64, rows).unwrap(), &want, 1e-5, "MXFP4 product");
        }
    }
    // 2-bit experts: gate and up, SwiGLU, down
    let mut expert = |rows: usize, k: usize| (r.bytes(experts * rows * k / 4), (0..experts * rows * k / 32).map(|_| (r.n(4) << 6 | 54 + r.n(8)) as u8).collect::<Vec<u8>>());
    let ((gq, gs), (dq, ds)) = (expert(2 * inter, d), expert(d, inter));
    let (gw, dw) = (two_bit(&gq, &gs), two_bit(&dq, &ds));
    let (gq, gs, dq, ds) = (g.upload(&gq).unwrap(), g.upload(&gs).unwrap(), g.upload(&dq).unwrap(), g.upload(&ds).unwrap());
    let (sel, wts, lim) = ([4i32, 0, 2, 1, 4, 3, 3, 2, 0], r.vec(9), 1.5f32);
    // (behind them the plan: each expert picked, and which picks took it)
    let mut plan = [&sel[..], &[0; 3], &[-1; 12], &[0; 12]].concat();
    for (n, e) in [4, 0, 2, 1, 3].into_iter().enumerate() {
        (plan[12 + n], plan[24 + n]) = (e, (0..9).filter(|&p| sel[p] == e).map(|p| 1 << p).sum());
    }
    let (selb, wtsb) = (g.upload(&plan).unwrap(), g.upload(&wts).unwrap());
    let gu = g.upload(&r.vec(t * 4 * rows)).unwrap(); // (the fourth of a token is the shared expert's, made elsewhere)
    let shared: Vec<f32> = g.download(gu.ptr, t * 4 * rows).unwrap();
    if let Some(&k) = serial.first() {
        g.launch(k, (rows.div_ceil(16) as u32, t as u32, 3), 256, smem(2, d), &[Arg::P(gq.ptr), Arg::P(gs.ptr), Arg::P(selb.ptr), Arg::P(q.ptr), Arg::P(s.ptr), Arg::P(gu.ptr), i(rows), i(d)]).unwrap();
        let one: Vec<f32> = g.download(gu.ptr, t * 4 * rows).unwrap();
        g.htod_sync(gu.ptr, &shared).unwrap();
        g.launch(gate_up, (rows.div_ceil(16) as u32, 3 * t as u32, 1), 256, smem(2 * t, d), &[Arg::P(gq.ptr), Arg::P(gs.ptr), Arg::P(selb.ptr), Arg::P(q.ptr), Arg::P(s.ptr), Arg::P(gu.ptr), i(rows), i(d), i(t)]).unwrap();
        assert!(g.download::<f32>(gu.ptr, t * 4 * rows).unwrap() == one, "gate and up, each expert once");
    } else {
        g.launch(gate_up, (rows.div_ceil(16) as u32, 3 * t as u32, 1), 256, smem(2 * t, d), &[Arg::P(gq.ptr), Arg::P(gs.ptr), Arg::P(selb.ptr), Arg::P(q.ptr), Arg::P(s.ptr), Arg::P(gu.ptr), i(rows), i(d), i(t)]).unwrap();
    }
    let raw: Vec<f32> = g.download(gu.ptr, t * 4 * rows).unwrap();
    g.launch(glu, ((inter as u32).div_ceil(256), t as u32, 4), 256, 0, &[Arg::P(gu.ptr), Arg::P(wtsb.ptr), Arg::P(q.ptr), Arg::P(s.ptr), i(inter), Arg::F(lim), i(t)]).unwrap();
    let hs = g.held(&q, &s, 0, 4 * t, inter);
    let y0 = r.vec(t * d);
    let part = g.alloc_zeroed(3 * t * d * 4).unwrap();
    g.htod_sync(y.ptr, &y0).unwrap();
    g.launch(down, (d.div_ceil(16) as u32, 3 * t as u32, 1), 256, smem(2 * t, inter), &[Arg::P(dq.ptr), Arg::P(ds.ptr), Arg::P(selb.ptr), Arg::P(q.ptr), Arg::P(s.ptr), Arg::P(part.ptr), i(d), i(inter), i(t)]).unwrap();
    g.launch(add, (d.div_ceil(256) as u32, t as u32, 1), 256, 0, &[Arg::P(part.ptr), Arg::P(y.ptr), i(d)]).unwrap();
    let mut got: Vec<Vec<f32>> = vec![g.download(y.ptr, t * d).unwrap()];
    if let Some(&k) = serial.get(1) {
        g.htod_sync(y.ptr, &y0).unwrap();
        g.launch(k, (d.div_ceil(16) as u32, t as u32, 1), 256, smem(6, inter), &[Arg::P(dq.ptr), Arg::P(ds.ptr), Arg::P(selb.ptr), Arg::P(q.ptr), Arg::P(s.ptr), Arg::P(y.ptr), i(d), i(inter)]).unwrap();
        got.push(g.download(y.ptr, t * d).unwrap());
    }
    for (j, x) in xs.iter().enumerate() {
        let mut want = y0[j * d..(j + 1) * d].to_vec();
        for p in 0..4 {
            let at = (j * 4 + p) * rows;
            let g1 = if p < 3 {
                let e = sel[j * 3 + p] as usize;
                let v = mv(&gw[e * rows * d..(e + 1) * rows * d], x);
                near(&raw[at..at + rows], &v, 1e-5, "2-bit gate and up");
                v
            } else {
                shared[at..at + rows].to_vec()
            };
            let h: Vec<f32> = (0..inter).map(|i| (g1[i].min(lim), g1[inter + i].clamp(-lim, lim))).map(|(g, u)| g / (1.0 + (-g).exp()) * u * if p < 3 { wts[j * 3 + p] } else { 1.0 }).collect();
            let cols = &hs[if p < 3 { j * 3 + p } else { 3 * t + j }];
            near(cols, &h, 0.03, "SwiGLU");
            if p < 3 {
                let e = sel[j * 3 + p] as usize;
                want.iter_mut().zip(mv(&dw[e * d * inter..(e + 1) * d * inter], cols)).for_each(|(w, v)| *w += v);
            }
        }
        got.iter().for_each(|got| near(&got[j * d..(j + 1) * d], &want, 1e-5, "2-bit down"));
    }
}

#[test]
fn attention() {
    let g = Dev::new();
    let [kv, attn] = ["ds_kv", "ds_attn"].map(|n| g.k(n));
    const HD: usize = 512;
    const HEADS: usize = 64;
    const RING: usize = 256;
    let mut r = Rng(0x1234_5678_9abc_def1);
    let rope = |v: &mut [f32], pos: usize, dir: f32| {
        for j in 0..32 {
            let (s, c) = (pos as f32 * 10000f32.powf(-(j as f32) / 32.0)).sin_cos();
            let (a, b) = (v[448 + 2 * j], v[449 + 2 * j]);
            (v[448 + 2 * j], v[449 + 2 * j]) = (a * c - b * s * dir, b * c + a * s * dir);
        }
    };
    // before and after the ring turns, a window still growing and a full one
    for (base, ctx, t) in [(0usize, 5usize, 3usize), (170, 128, 3), (1000, 100, 4)] {
        let pos = base + ctx;
        let (x, w) = (r.vec((ctx + t) * HD), r.vec(HD));
        let ring = g.alloc_zeroed(RING * HD * 2).unwrap();
        let (xb, wb) = (g.upload(&x).unwrap(), g.upload(&w).unwrap());
        g.launch(kv, ((ctx + t) as u32, 1, 1), HD as u32, 0, &[Arg::P(xb.ptr), i(HD), Arg::P(wb.ptr), Arg::P(ring.ptr), i(RING), i(base), Arg::F(1e-20)]).unwrap();
        let mut keys = vec![];
        for (n, x) in x.chunks_exact(HD).enumerate() {
            let s = (x.iter().map(|v| v * v).sum::<f32>() / HD as f32).sqrt().recip();
            let mut v: Vec<f32> = x.iter().zip(&w).map(|(x, w)| x * s * w).collect();
            rope(&mut v, base + n, 1.0);
            let got: Vec<f32> = g.download::<u16>(ring.ptr + ((base + n) % RING * HD * 2) as u64, HD).unwrap().iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
            near(&got, &v, 0.05, "keys");
            keys.push(got);
        }
        let (q, sinks) = (r.vec(t * HEADS * HD), r.vec(HEADS));
        let (qb, sb) = (g.upload(&q).unwrap(), g.upload(&sinks).unwrap());
        let (oq, os) = (g.alloc_zeroed(2 * t * HEADS * HD / 2).unwrap(), g.alloc_zeroed(2 * t * HEADS * HD / 32 * 8).unwrap());
        g.launch(attn, (t as u32, HEADS as u32, 1), HD as u32, 0, &[Arg::P(qb.ptr), Arg::P(ring.ptr), Arg::P(sb.ptr), Arg::P(oq.ptr), Arg::P(os.ptr), i(RING), i(pos), i(base), i(t)]).unwrap();
        let o = g.held(&oq, &os, 0, t, HEADS * HD);
        for j in 0..t {
            for h in 0..HEADS {
                let mut q = q[(j * HEADS + h) * HD..(j * HEADS + h + 1) * HD].to_vec();
                rope(&mut q, pos + j, 1.0);
                let sc: Vec<f32> = keys.iter().map(|k| k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() / (HD as f32).sqrt()).collect();
                let m = sc.iter().cloned().fold(sinks[h], f32::max);
                let z = sc.iter().map(|s| (s - m).exp()).sum::<f32>() + (sinks[h] - m).exp();
                let mut want = vec![0f32; HD];
                for (s, k) in sc.iter().zip(&keys) {
                    want.iter_mut().zip(k).for_each(|(w, k)| *w += (s - m).exp() / z * k);
                }
                rope(&mut want, pos + j, -1.0);
                near(&o[j][h * HD..(h + 1) * HD], &want, 0.04, "attention");
            }
        }
    }
}

#[test]
fn router_and_picks() {
    let g = Dev::new();
    let [gate, plan, blocks, pick, below] = ["ds_gate", "ds_route_plan", "ds_pick_blocks", "ds_pick", "ds_below"].map(|n| g.k(n));
    let mut r = Rng(0xfeed_beef_cafe_f00d);
    let bf = |v: &[f32]| -> Vec<half::bf16> { v.iter().map(|&x| half::bf16::from_f32(x)).collect() };
    let (e, d, t, scale) = (128usize, 5120usize, 3usize, 1.5f32);
    let (w, x, bias) = (bf(&r.vec(e * d)), r.vec(t * d), r.vec(e));
    // 20 experts kept, their matrices in another order
    let mut slot = vec![-1i32; e];
    (0..20).for_each(|s| slot[(s * 37 + 5) % e] = 19 - s as i32);
    let (wb, xb, bb, sb) = (g.upload(&w).unwrap(), g.upload(&x).unwrap(), g.upload(&bias).unwrap(), g.upload(&slot).unwrap());
    let (l, sel, wts, count) = (g.alloc_zeroed(t * e * 4).unwrap(), g.alloc_zeroed(36 * 4).unwrap(), g.alloc_zeroed(36).unwrap(), g.alloc_zeroed(e * 4).unwrap());
    g.launch(gate, (e as u32, t as u32, 1), 256, 0, &[Arg::P(wb.ptr), Arg::P(xb.ptr), Arg::P(l.ptr), i(e), i(d)]).unwrap();
    let taken = || (g.download::<i32>(sel.ptr, 36).unwrap(), g.download::<f32>(wts.ptr, 9).unwrap());
    let serial = g.fp4.then(|| {
        g.launch(g.k("ds_route"), (t as u32, 1, 1), 128, 0, &[Arg::P(l.ptr), Arg::P(bb.ptr), Arg::P(sb.ptr), Arg::P(sel.ptr), Arg::P(wts.ptr), Arg::P(0), i(e), Arg::F(scale)]).unwrap();
        taken()
    });
    g.launch(plan, (1, 1, 1), 128 * t as u32, 0, &[Arg::P(l.ptr), Arg::P(bb.ptr), Arg::P(sb.ptr), Arg::P(sel.ptr), Arg::P(wts.ptr), Arg::P(count.ptr), i(e), i(t), Arg::F(scale)]).unwrap();
    let (logits, (sel, wts)) = (g.download::<f32>(l.ptr, t * e).unwrap(), taken());
    assert!(serial.is_none_or(|(s, w)| s[..9] == sel[..9] && w == wts), "routed one by one");
    // each expert picked once, with the picks that took it
    for p in 0..9 {
        let mine: Vec<usize> = (0..9).filter(|&u| sel[24 + u] >> p & 1 == 1).collect();
        assert!(mine.len() == 1 && sel[12 + mine[0]] == sel[p], "pick {p}: {sel:?}");
    }
    let w: Vec<f32> = w.iter().map(|x| x.to_f32()).collect();
    let mut counts = vec![0u32; e];
    for j in 0..t {
        let l = mv(&w, &x[j * d..(j + 1) * d]);
        near(&logits[j * e..(j + 1) * e], &l, 1e-5, "router");
        let sc: Vec<f32> = logits[j * e..(j + 1) * e].iter().map(|&v| ((-v.abs()).exp().ln_1p() + v.max(0.0)).sqrt()).collect();
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| (sc[b] + bias[b]).total_cmp(&(sc[a] + bias[a])));
        order[..3].iter().for_each(|&x| counts[x] += 1);
        let kept: Vec<usize> = order.into_iter().filter(|&x| slot[x] >= 0).take(3).collect();
        assert_eq!(sel[j * 3..j * 3 + 3], kept.iter().map(|&x| slot[x]).collect::<Vec<_>>()[..]);
        let sum: f32 = kept.iter().map(|&x| sc[x]).sum();
        near(&wts[j * 3..j * 3 + 3], &kept.iter().map(|&x| sc[x] * scale / sum).collect::<Vec<_>>(), 1e-5, "weights");
    }
    assert_eq!(g.download::<u32>(count.ptr, e).unwrap(), counts);

    // the best of a draft vocabulary, given the token before it; a last block that is not full, and equal values
    let host = HostBuf::new(64).unwrap();
    for v in [64usize, 1000, 32768] {
        let (mh, me, prev) = (bf(&r.vec(v * 256)), bf(&r.vec(7 * 256)), 4i32);
        let ids: Vec<i32> = (0..v as i32).map(|x| 3 * x + 1).collect();
        let mut logits = r.vec(v);
        let bias = mv(&mh.iter().map(|x| x.to_f32()).collect::<Vec<_>>(), &me[4 * 256..5 * 256].iter().map(|x| x.to_f32()).collect::<Vec<_>>());
        for top in [0usize, v / 2, v - 1] {
            // the best by a little
            logits[top] = logits.iter().zip(&bias).map(|(a, b)| a + b).fold(f32::MIN, f32::max) + 1.0 - bias[top];
            let all: Vec<f32> = logits.iter().zip(&bias).map(|(a, b)| a + b).collect();
            let (mb, eb, ib, lb, pb) = (g.upload(&mh).unwrap(), g.upload(&me).unwrap(), g.upload(&ids).unwrap(), g.upload(&logits).unwrap(), g.upload(&[prev]).unwrap());
            let n = v.div_ceil(64);
            let (part, val, sums) = (g.alloc_zeroed(n * 16).unwrap(), g.alloc_zeroed(v * 4).unwrap(), g.alloc_zeroed(16 * 4).unwrap());
            g.launch(blocks, (n as u32, 1, 1), 256, 0, &[Arg::P(lb.ptr), Arg::P(mb.ptr), Arg::P(eb.ptr), Arg::P(pb.ptr), Arg::P(part.ptr), i(v), Arg::P(val.ptr)]).unwrap();
            g.launch(pick, (1, 1, 1), 1024, 0, &[Arg::P(part.ptr), Arg::P(ib.ptr), i(n), Arg::P(pb.ptr), Arg::P(host.dev_ptr(&g).unwrap())]).unwrap();
            g.launch(below, (8, 1, 1), 1024, 0, &[Arg::P(val.ptr), Arg::P(ib.ptr), Arg::P(pb.ptr), i(v), Arg::P(sums.ptr)]).unwrap();
            g.sync().unwrap();
            let best = (0..v).max_by(|&a, &b| all[a].total_cmp(&all[b])).unwrap();
            let p = 1.0 / all.iter().map(|x| ((x - all[best]) as f64).exp()).sum::<f64>();
            assert_eq!((best, g.download::<i32>(pb.ptr, 1).unwrap()[0], host.as_slice::<i32>()[0]), (top, top as i32, ids[top]));
            assert!((host.as_slice::<f32>()[1] as f64 - p).abs() < 1e-4, "{} {p}", host.as_slice::<f32>()[1]);
            // every value kept; the lower ids' and the squares' sums around the token picked
            near(&g.download::<f32>(val.ptr, v).unwrap(), &all, 1e-4, "values");
            let part = g.download::<f32>(sums.ptr, 16).unwrap();
            let share = |x: f32| ((x - all[best]) as f64).exp();
            let (l, q) = (all[..best].iter().map(|&x| share(x)).sum::<f64>(), all.iter().map(|&x| share(x).powi(2)).sum::<f64>());
            for (k, want) in [l, q].into_iter().enumerate() {
                let got: f64 = (0..8).map(|b| part[2 * b + k] as f64).sum();
                assert!((got - want).abs() <= 1e-3 * want.max(1e-3), "sum {k}: {got} {want}");
            }
            logits[top] = 0.0;
        }
    }
}

#[test]
fn races() {
    use luma::gpumodel::dspark::RACE_FIT;
    use luma::noise::{noise, row_key};
    let g = Dev::new();
    let [blocks, pick] = ["ds_race_blocks", "ds_race_pick"].map(|n| g.k(n));
    let mut r = Rng(0xfeed_beef_cafe_f00d);
    let bf = |v: &[f32]| -> Vec<half::bf16> { v.iter().map(|&x| half::bf16::from_f32(x)).collect() };
    let fit = g.upload(RACE_FIT.as_flattened()).unwrap();
    let host = HostBuf::new(64).unwrap();
    let (mut other, mut likeliest) = (0, 0);
    for round in 0..240u64 {
        let (v, prev, j) = ([64usize, 1000, 32768][round as usize % 3], 4i32, round as usize / 3 % 3);
        let (inv_t, key) = ([1.0f32, 1.25][round as usize % 2], row_key(11, round));
        let (mh, me) = (bf(&r.vec(v * 256)), bf(&r.vec(7 * 256)));
        // ids out of order, as words of the conversation leave them; a few tokens stand out
        let ids: Vec<i32> = (0..v as i32).map(|x| if x % 5 == 0 { 120_000 - x } else { 3 * x + 1 }).collect();
        let bias = mv(&mh.iter().map(|x| x.to_f32()).collect::<Vec<_>>(), &me[4 * 256..5 * 256].iter().map(|x| x.to_f32()).collect::<Vec<_>>());
        let mut want: Vec<f32> = r.vec(v).iter().map(|x| 0.3 * x).collect();
        for k in 0..4 {
            want[r.n(v as u64) as usize] = 9.0 + 3.0 * r.f() - k as f32;
        }
        let logits: Vec<f32> = want.iter().zip(&bias).map(|(w, b)| w - b).collect();
        let (mb, eb, ib, lb, pb) = (g.upload(&mh).unwrap(), g.upload(&me).unwrap(), g.upload(&ids).unwrap(), g.upload(&logits).unwrap(), g.upload(&[prev]).unwrap());
        let n = v.div_ceil(64);
        let part = g.alloc_zeroed(n * 32).unwrap();
        g.launch(blocks, (n as u32, 1, 1), 256, 0, &[Arg::P(lb.ptr), Arg::P(mb.ptr), Arg::P(eb.ptr), Arg::P(pb.ptr), Arg::P(ib.ptr), Arg::F(inv_t), Arg::P(key), Arg::P(part.ptr), i(v)]).unwrap();
        g.launch(pick, (1, 1, 1), 1024, 0, &[Arg::P(part.ptr), Arg::P(ib.ptr), i(n), Arg::P(key), Arg::P(fit.ptr + (j * 64) as u64), Arg::P(pb.ptr), Arg::P(host.dev_ptr(&g).unwrap())]).unwrap();
        g.sync().unwrap();
        // the same on the CPU
        let val: Vec<f32> = want.iter().map(|x| x * inv_t).collect();
        let z: Vec<f32> = val.iter().zip(&ids).map(|(x, &t)| 0.85 * x + noise(key, t as u32)).collect();
        let best = |v: &[f32], but: usize| (0..v.len()).filter(|&k| k != but).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
        let (win, top) = (best(&z, usize::MAX), best(&val, usize::MAX));
        let second = z[best(&z, win)];
        let sum: f64 = val.iter().map(|x| ((x - val[top]) as f64).exp()).sum();
        let p = |k: usize| (((val[k] - val[top]) as f64).exp() / sum) as f32;
        let squares: f32 = (0..v).map(|k| p(k) * p(k)).sum();
        let f = &RACE_FIT[j];
        let open = (1.001 - squares.min(1.0)).ln();
        let odds = |p: f32| { let p = p.clamp(1e-6, 1.0 - 1e-6); (p / (1.0 - p)).ln().clamp(-9.0, 9.0) };
        let y = |f: &[f32], d: f32, k: usize| { let (t, o) = ((0.5 * d).tanh(), odds(p(k))); f[0] + f[1] * t + f[2] * d + open * (f[3] + f[4] * t) + o * (f[5] + f[6] * t) + if f.len() == 9 && win == top { f[7] + f[8] * t } else { 0.0 } };
        let (a, b) = (y(&f[..9], (z[win] - second).min(8.0), win), if win == top { f32::MIN } else { y(&f[9..], (z[top] - z[win]).max(-8.0), top) });
        let (h, x) = (host.as_slice::<i32>(), host.as_slice::<f32>());
        let what = format!("round {round}: {:?} {:?}", &h[..3], &x[..8]);
        // (values from the CPU are off by some 1e-4: a race or a choice that close may go either way)
        assert!(h[2] == ids[win] || z[win] - second < 1e-2, "{what}, winner {}", ids[win]);
        if h[2] != ids[win] {
            continue;
        }
        near(&x[3..8], &[z[win], second, p(win), p(top), squares], 1e-2, &what);
        let (at, y) = if b > a { (top, b) } else { (win, a) };
        if (a - b).abs() > 1e-2 {
            assert_eq!((h[0], g.download::<i32>(pb.ptr, 1).unwrap()[0]), (ids[at], at as i32), "{what}");
        }
        assert!((x[1] - 1.0 / (1.0 + (-y).exp())).abs() < 1e-2, "{what}, chance of {y}");
        (other, likeliest) = (other + (win != top) as usize, likeliest + (b > a) as usize);
    }
    assert!(other > 20 && likeliest > 0, "{other} winners were not the likeliest, {likeliest} of them given up for it");
}
