//! DSpark, the checkpoint's own draft model (`mtp.*`; `crate::dspark` is its CPU reference), cut down to fit beside the experts:
//! three stages with a window of 128 tokens and a few of their experts, which read what the target's layers 37-39 take in and
//! guess the next tokens all at once. Its guesses only choose what a several-token pass checks (pass.rs), never an output.
//! Weights: a directory with `drafter.safetensors` and `config.json` (docs/formats.md, quant/dspark_pack.py). Matrix
//! products run on the FP4 tensor cores of compute capability 12.0 (kernels/sm120a.cu), elsewhere on the 4-bit integer ones
//! (kernels/dspark_int4.cuh): the same weights, activations in other roundings, so a few guesses differ.
use super::*;

/// positions a stage's ring of keys and values holds: the window and room for guesses
const RING: usize = 256;
const WINDOW: usize = 128;
/// rows of one launch at most, and rows of features kept until then
const ROWS: usize = 4;
const KEPT: usize = 2 * ROWS;
/// tokens guessed at once
pub const GUESSES: usize = 3;
const HD: usize = 512;
const HEADS: usize = 64;
const Q_RANK: usize = 1280;
const O_RANK: usize = 8192;
const RANK: usize = 256;
/// experts of a stage in the checkpoint
const EXPERTS: usize = 128;
/// calls between two writes of LUMA_DSPARK_COUNTS
const COUNT_EVERY: usize = 512;
/// ids a block of ds_pick_blocks looks at
const PICKS: usize = 64;
/// where `host` takes ds_below's sums, in f32, and how many a guess has
const BELOW: usize = 512;
const SUMS: usize = 16;
/// f32s of a block of ds_race_blocks; where `host` takes ds_race_pick's results, and how many a guess has
const RACE_PART: usize = 8;
const RACED: usize = BELOW + GUESSES * SUMS;
const RACE_OUT: usize = 8;
/// ds_race_pick's constants by place, fitted to where the target's races went: the chance that the draft model's own
/// winner wins there too, then that its likeliest token does where another one won here
#[rustfmt::skip]
pub const RACE_FIT: [[f32; 16]; GUESSES] = [
    [-0.808, 0.974, 0.376, -0.218, 0.009, 0.106, -0.046, 0.204, -0.031, -0.677, 1.034, 0.267, -0.159, -0.619, 0.285, -0.610],
    [-1.148, 0.564, 0.292, -0.317, -0.045, 0.107, -0.083, 0.151, 0.107, -1.043, 0.533, 0.180, -0.231, -0.603, 0.349, -0.472],
    [-1.389, 0.344, 0.234, -0.392, -0.076, 0.140, -0.164, 0.226, 0.175, -1.227, 0.148, 0.183, -0.323, -0.634, 0.317, -0.472],
];

/// `words.safetensors` beside the pack: every token's rows of `head` and `markov_head`. With it the draft vocabulary follows the
/// conversation (`Dspark::words`).
struct Words {
    st: crate::safetensors::SafeTensors,
    /// all tokens, the most frequent in text first
    order: Vec<u32>,
    /// the token of each row of the draft vocabulary
    rows: Vec<u32>,
}

/// MXFP4 or 2-bit words and block scales (kernels/sm120a.cu)
struct W {
    q: Buf,
    s: Buf,
    rows: usize,
    k: usize,
}

struct Stage {
    qkv: W,
    wq_b: W,
    wo_a: W,
    wo_b: W,
    q_norm: Buf,
    sink: Buf,
    ffn_norm: Buf,
    /// the norm of what follows the stage's FFN: the next stage's input, or the head's
    next_norm: Buf,
    hc_attn: [Buf; 3],
    hc_ffn: [Buf; 3],
    gate: Buf,
    bias: Buf,
    /// i32 [EXPERTS]: where an expert's matrices lie in `gu` and `dn`, -1 where they were left out
    slot: Buf,
    gu: W,
    dn: W,
    sh_gu: W,
    sh_dn: W,
}

pub(super) struct Dspark {
    k: HashMap<&'static str, Kernel>,
    /// the products run on FP4 tensor cores
    fp4: bool,
    d: usize,
    inter: usize,
    v: usize,
    /// the target's layers whose input it reads
    pub(super) layers: Vec<usize>,
    eps: f32,
    hc_eps: f32,
    sinkhorn: usize,
    route_scale: f32,
    limit: f32,
    main_proj: W,
    main_norm: Buf,
    ctx_kv: W,
    kv_norm: Buf,
    attn_norm: Buf,
    stages: Vec<Stage>,
    head: W,
    markov_head: Buf,
    /// [v + 1][RANK]: the draft vocabulary's rows, then the newest token's
    markov: Buf,
    ids: Buf,
    /// every token's row of `markov`, bf16
    markov_host: Vec<u16>,
    words: Option<Words>,
    /// [stage][RING][HD] bf16, positions `base` to below `next`
    rings: Buf,
    base: usize,
    next: usize,
    /// rows of `feat` the rings do not count yet, their positions from `next` on
    kept: usize,
    /// of these, the first that are in the rings already (`ahead`), once `ahead_ev` is reached where `pending`
    done: usize,
    ahead_ev: crate::gpu::Event,
    pending: bool,
    /// f32 [KEPT][layers x d]
    feat: Buf,
    /// a prompt's last rows, the same
    tail: Buf,
    x: Buf,
    x0: Buf,
    h: Buf,
    a: Buf,
    hx: Buf,
    mix: Buf,
    mix0: Buf,
    part: Buf,
    /// columns (two a row of activations) and `scale` bytes for each 32 values of one
    q: Buf,
    s: Buf,
    scale: usize,
    y: Buf,
    qkv: Buf,
    qs: Buf,
    sel: Buf,
    wts: Buf,
    pick: Buf,
    /// f32 [v]: what the last guess was picked from
    val: Buf,
    /// `RACE_FIT`
    race_fit: Buf,
    /// LUMA_DSPARK_COUNTS: the file, the picks it had at load, those since (u32 [stage][EXPERTS]), the calls
    counts: Option<(std::path::PathBuf, Vec<u64>, Buf)>,
    calls: usize,
    /// the stream mixes' and shared-expert branches on the aux stream
    fork: crate::gpu::Event,
    join: crate::gpu::Event,
    fork2: crate::gpu::Event,
    join2: crate::gpu::Event,
    /// [GUESSES][token, probability], then a row of `markov`, `ds_below`'s sums (`BELOW`) and a row of `x` on their way
    host: crate::gpu::HostBuf,
    host_dev: u64,
    #[cfg(test)]
    prof: std::cell::RefCell<Option<HashMap<(&'static str, (u32, u32, u32)), (f64, usize)>>>,
}

/// A guess at a token and the probability the draft model gives it; in a race, the chance that it wins the target's
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guess {
    pub tok: u32,
    pub p: f32,
    /// the probability of the tokens with lower ids; the sum of all squared probabilities
    below: f32,
    squares: f32,
}

/// `Guess::drawn`'s constants by place, fitted to recorded replies: log of the distance's scale and its slope, log-odds of the
/// share where the draw says nothing and its slope
const DRAWN: ([f32; GUESSES], f32, [f32; GUESSES], f32) = ([-2.77, -2.85, -2.93], 0.73, [-0.65, 0.2, 0.71], -0.78);

impl Guess {
    /// The probability that a request sampling from the whole vocabulary at temperature 1 picks this guess, the `j`-th, where it draws
    /// `u`: it takes the token whose stretch of [0, 1), in the order of ids, holds `u`. The draft model's stretches are about where the
    /// model's are, the further off the less sure it is.
    pub fn drawn(&self, j: usize, u: f64) -> f32 {
        let (scale, by, blind, blind_by) = DRAWN;
        let (u, sigmoid) = (u as f32, |x: f32| 1.0 / (1.0 + (-x).exp()));
        let unsure = (1.001 - self.squares.min(1.0)).ln();
        let (z, e) = ((scale[j] + by * unsure).exp(), sigmoid(blind[j] + blind_by * unsure));
        let above = self.below + self.p;
        let up = if above > 1.0 - 1e-6 { 1.0 } else { sigmoid((above - u) / z) };
        let down = if self.below < 1e-9 { 0.0 } else { sigmoid((self.below - u) / z) };
        (1.0 - e) * (up - down).max(0.0) + e * self.p
    }
}

/// 1 / temperature and the places' keys (`noise::row_key`)
pub type Race = Option<(f32, [u64; GUESSES])>;

fn i(v: usize) -> Arg {
    Arg::I(v as i32)
}

fn at(b: &Buf, n: usize) -> Arg {
    Arg::P(b.ptr + n as u64)
}

impl Dspark {
    /// `noise`: the embedding of the token that stands for one to be guessed
    pub(super) fn load(g: &Gpu, c: &crate::model::Config, dir: &std::path::Path, embed: impl Fn(usize, &mut [f32])) -> Result<Dspark> {
        let mut k = HashMap::new();
        let fp4 = g.kernel_120a("ds_gemv")?.is_some();
        for n in ["ds_slices", "ds_norm_slices", "ds_gemv", "ds_kv", "ds_attn", "ds_gate", "ds_route_plan", "ds_gate_up_dedup", "ds_glu", "ds_down_dedup", "ds_down_add", "ds_pick_blocks", "ds_pick", "ds_race_blocks", "ds_race_pick", "ds_below", "ds_mean", "ds_mean_hb", "ds_start"] {
            k.insert(n, g.kernel_120a(n)?.map_or_else(|| g.kernel(n), Ok)?);
        }
        if fp4 {
            for n in ["ds_route", "ds_gate_up", "ds_down"] {
                k.insert(n, g.kernel_120a(n)?.unwrap());
            }
            for n in ["ds_gemv", "ds_gate_up", "ds_gate_up_dedup", "ds_down", "ds_down_dedup"] {
                g.set_smem(k[n], 2 * ROWS * (15360 / 8 + 15360 / 128) * 4)?;
            }
        }
        for n in ["hc_bcast", "hc_pre_rms_rows", "hc_part", "hc_reduce_finish", "ablate_post_pre_norm_rows", "ablate_tail_cl"] {
            k.insert(n, g.kernel(n)?);
        }
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).map_err(|e| anyhow::anyhow!("LUMA_DSPARK {}: {e}", dir.display()))?)?;
        let n = |k: &str| cfg[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow::anyhow!("DSpark: no `{k}` in config.json"));
        let f = |k: &str| cfg[k].as_f64().map(|v| v as f32).ok_or_else(|| anyhow::anyhow!("DSpark: no `{k}` in config.json"));
        let list = |v: &serde_json::Value| -> Vec<usize> { v.as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default() };
        let (d, inter, v, layers) = (n("dim")?, n("inter")?, n("vocab")?, list(&cfg["target_layers"]));
        // [stage]: the experts kept
        let experts: Vec<Vec<usize>> = cfg["experts"].as_array().map(|a| a.iter().map(list).collect()).unwrap_or_default();
        anyhow::ensure!(cfg["format"] == "dspark-1" && d == c.dim && c.hc == 4 && c.head_dim == HD && c.n_heads == HEADS && v <= 1024 * PICKS && layers.iter().all(|&l| l < c.n_layers), "DSpark: not a drafter of this model");
        anyhow::ensure!(!experts.is_empty() && experts.iter().all(|e| e.len() >= 3 && e.iter().all(|&x| x < EXPERTS)), "DSpark: three experts a stage at least");
        let st = crate::safetensors::SafeTensors::open_file(&dir.join("drafter.safetensors"))?;
        let raw = |n: &str, bytes: usize| -> Result<Buf> {
            let b = st.bytes(st.get(n)?);
            anyhow::ensure!(b.len() == bytes, "DSpark: {n} has {} bytes, not {bytes}", b.len());
            g.upload(b)
        };
        let w = |n: &str, rows: usize, k: usize, bits: usize| -> Result<W> { Ok(W { q: raw(&format!("{n}.q"), rows * k * bits / 8)?, s: raw(&format!("{n}.s"), rows * k / 32)?, rows, k }) };
        let fz = |n: usize| g.alloc_zeroed(n * 4);
        let stages = (0..experts.len())
            .map(|z| {
                let m = |n: &str, rows: usize, k: usize| w(&format!("{z}.{n}"), rows, k, 4);
                let r = |n: &str, len: usize| raw(&format!("{z}.{n}"), len);
                let e = experts[z].len();
                let mut slot = [-1i32; EXPERTS];
                experts[z].iter().enumerate().for_each(|(s, &x)| slot[x] = s as i32);
                Ok(Stage {
                    qkv: m("qkv", Q_RANK + HD, d)?,
                    wq_b: m("wq_b", HEADS * HD, Q_RANK)?,
                    wo_a: m("wo_a", O_RANK, HEADS * HD / 8)?,
                    wo_b: m("wo_b", d, O_RANK)?,
                    q_norm: r("q_norm", Q_RANK * 4)?,
                    sink: r("sink", HEADS * 4)?,
                    ffn_norm: r("ffn_norm", d * 4)?,
                    next_norm: if z + 1 < experts.len() { raw(&format!("{}.attn_norm", z + 1), d * 4)? } else { raw("norm", d * 4)? },
                    hc_attn: [r("hc_attn_fn", 24 * 4 * d * 4)?, r("hc_attn_scale", 12)?, r("hc_attn_base", 96)?],
                    hc_ffn: [r("hc_ffn_fn", 24 * 4 * d * 4)?, r("hc_ffn_scale", 12)?, r("hc_ffn_base", 96)?],
                    gate: r("gate", EXPERTS * d * 2)?,
                    bias: r("bias", EXPERTS * 4)?,
                    slot: g.upload(&slot)?,
                    gu: w(&format!("{z}.gu"), e * 2 * inter, d, 2)?,
                    dn: w(&format!("{z}.dn"), e * d, inter, 2)?,
                    sh_gu: m("sh_gu", 2 * inter, d)?,
                    sh_dn: m("sh_dn", d, inter)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (nl, z) = (layers.len(), stages.len());
        let kv_norm: Vec<u8> = (0..z).map(|z| Ok(st.bytes(st.get(&format!("{z}.kv_norm"))?).to_vec())).collect::<Result<Vec<_>>>()?.concat();
        let markov_host: Vec<u16> = st.bytes(st.get("markov_embed")?).chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        anyhow::ensure!(markov_host.len() == c.vocab * RANK, "DSpark: made for {} tokens, not {}", markov_host.len() / RANK, c.vocab);
        let ids: Vec<u8> = st.bytes(st.get("ids")?).to_vec();
        let mut markov: Vec<u16> = ids.chunks_exact(4).flat_map(|b| { let t = u32::from_le_bytes(b.try_into().unwrap()) as usize; markov_host[t * RANK..(t + 1) * RANK].iter().copied() }).collect();
        markov.resize((v + 1) * RANK, 0);
        let path = dir.join("words.safetensors");
        let words = if path.exists() {
            let all = crate::safetensors::SafeTensors::open_file(&path)?;
            for (n, row) in [("head.q", d / 2), ("head.s", d / 32), ("markov_head", RANK * 2), ("order", 4)] {
                anyhow::ensure!(all.get(n).map(|t| all.bytes(t).len()).is_ok_and(|b| b == c.vocab * row), "DSpark: words.safetensors: {n} is not {} rows of {row} bytes", c.vocab);
            }
            let u = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect() };
            let order = u(all.bytes(all.get("order")?));
            anyhow::ensure!(order.iter().all(|&t| (t as usize) < c.vocab), "DSpark: words.safetensors: `order` has tokens beyond the vocabulary");
            Some(Words { st: all, order, rows: u(&ids) })
        } else {
            None
        };
        // rows of the input: the newest token's embedding, then the noise token's
        let mut x0 = vec![0f32; ROWS * d];
        embed(n("noise")?, &mut x0[..d]);
        for r in 1..ROWS {
            x0.copy_within(..d, r * d);
        }
        let counts = match std::env::var_os("LUMA_DSPARK_COUNTS").filter(|v| !v.is_empty()) {
            Some(p) => {
                // an existing file is continued
                let mut had = vec![0u64; z * EXPERTS];
                let rows: Vec<(usize, usize, u64)> = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
                rows.into_iter().filter(|r| r.0 < z && r.1 < EXPERTS).for_each(|(l, e, n)| had[l * EXPERTS + e] = n);
                Some((p.into(), had, g.alloc_zeroed(z * EXPERTS * 4)?))
            }
            None => None,
        };
        let host = crate::gpu::HostBuf::new((d + 1024) * 4)?;
        let host_dev = host.dev_ptr(g)?;
        // the widest columns: the attention's outputs
        let cols = 2 * ROWS * (HEADS * HD).max(nl * d).max(4 * inter);
        // a block's UE8M0 byte, or DsScale (kernels/dspark_int4.cuh)
        let scale = if fp4 { 1 } else { 8 };
        Ok(Dspark {
            main_proj: w("main_proj", d, nl * d, 4)?,
            main_norm: raw("main_norm", d * 4)?,
            ctx_kv: w("ctx_kv", z * HD, d, 4)?,
            kv_norm: g.upload(&kv_norm)?,
            attn_norm: raw("0.attn_norm", d * 4)?,
            stages,
            head: w("head", v, d, 4)?,
            markov_head: raw("markov_head", v * RANK * 2)?,
            markov: g.upload(&markov)?,
            ids: g.upload(&ids)?,
            markov_host,
            words,
            rings: g.alloc_zeroed(z * RING * HD * 2)?,
            base: 0,
            next: 0,
            kept: 0,
            done: 0,
            ahead_ev: g.event()?,
            pending: false,
            feat: fz(KEPT * nl * d)?,
            tail: fz(WINDOW * nl * d)?,
            x: fz(ROWS * d)?,
            x0: g.upload(&x0)?,
            h: fz(ROWS * 4 * d)?,
            a: fz(ROWS * d)?,
            hx: fz(ROWS * d)?,
            mix: fz(2 * ROWS * 24)?,
            mix0: g.upload(&(0..ROWS * 24).map(|k| if k % 24 == 0 { 1f32 } else { 0.0 }).collect::<Vec<_>>())?,
            part: fz(ROWS * 25 * 8)?,
            q: g.alloc_zeroed(cols / 2)?,
            s: g.alloc_zeroed(cols / 32 * scale)?,
            scale,
            y: fz(ROWS * v.max(O_RANK).max(8 * inter))?,
            qkv: fz(ROWS * (Q_RANK + HD))?,
            qs: fz(ROWS * HEADS * HD)?,
            sel: fz(ROWS * 3 + 32)?,
            wts: fz(ROWS * 3)?,
            pick: fz(RACE_PART * v.div_ceil(PICKS) + 4)?,
            val: fz(v)?,
            race_fit: g.upload(RACE_FIT.as_flattened())?,
            counts,
            calls: 0,
            fork: g.event()?,
            join: g.event()?,
            fork2: g.event()?,
            join2: g.event()?,
            host,
            host_dev,
            #[cfg(test)]
            prof: Default::default(),
            k,
            fp4,
            d,
            inter,
            v,
            layers,
            eps: c.eps,
            hc_eps: c.hc_eps,
            sinkhorn: c.sinkhorn_iters,
            route_scale: f("route_scale")?,
            limit: f("swiglu_limit")?,
        })
    }

    fn go(&self, g: &Gpu, name: &'static str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        #[cfg(test)]
        if let Some(p) = self.prof.borrow_mut().as_mut() {
            g.sync()?;
            let t0 = std::time::Instant::now();
            g.launch(self.k[name], grid, block, smem, args)?;
            g.sync()?;
            let e = p.entry((name, grid)).or_insert((0f64, 0usize));
            (e.0, e.1) = (e.0 + t0.elapsed().as_secs_f64() * 1e6, e.1 + 1);
            return Ok(());
        }
        g.launch(self.k[name], grid, block, smem, args)
    }

    fn go_cl(&self, g: &Gpu, name: &'static str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg], cluster: u32) -> Result<()> {
        #[cfg(test)]
        if let Some(p) = self.prof.borrow_mut().as_mut() {
            g.sync()?;
            let t0 = std::time::Instant::now();
            g.launch_cluster(self.k[name], grid, block, smem, args, cluster)?;
            g.sync()?;
            let e = p.entry((name, grid)).or_insert((0f64, 0usize));
            (e.0, e.1) = (e.0 + t0.elapsed().as_secs_f64() * 1e6, e.1 + 1);
            return Ok(());
        }
        g.launch_cluster(self.k[name], grid, block, smem, args, cluster)
    }

    /// The tokens it can guess become those of `text` and, for the rows left, the most frequent ones
    pub(super) fn words(&mut self, g: &Gpu, text: &[u32]) -> Result<()> {
        let Some(w) = &mut self.words else { return Ok(()) };
        let row = |n: &str, t: u32, bytes: usize| -> Result<&[u8]> { Ok(&w.st.bytes(w.st.get(n)?)[t as usize * bytes..(t as usize + 1) * bytes]) };
        let (q, s, m) = (self.d / 2, self.d / 32, RANK * 2);
        let swaps = crate::dspark::vocabulary_swaps(&w.rows, &w.order, text);
        for &(r, t) in &swaps {
            g.htod(self.head.q.ptr + (r * q) as u64, row("head.q", t, q)?)?;
            g.htod(self.head.s.ptr + (r * s) as u64, row("head.s", t, s)?)?;
            g.htod(self.markov_head.ptr + (r * m) as u64, row("markov_head", t, m)?)?;
            g.htod(self.markov.ptr + (r * m) as u64, &self.markov_host[t as usize * RANK..(t as usize + 1) * RANK])?;
            g.htod(self.ids.ptr + (r * 4) as u64, &[t])?;
        }
        swaps.iter().for_each(|&(r, t)| w.rows[r] = t);
        g.sync()
    }

    /// bytes a row of features takes
    fn row(&self) -> usize {
        self.layers.len() * self.d * 4
    }

    /// rows of a prompt's end whose features `tail` takes
    pub(super) fn window(&self) -> usize {
        WINDOW
    }

    /// Feature `n` of `t` rows, the mean of the streams h [t][4][d] (bf16: `hb`), into rows [..][layers][d] at `dst`
    pub(super) fn feature(&self, g: &Gpu, h: u64, hb: bool, n: usize, t: usize, dst: u64) -> Result<()> {
        self.go(g, if hb { "ds_mean_hb" } else { "ds_mean" }, ((self.d as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(h), Arg::P(dst + (n * self.d * 4) as u64), i(self.d), i(self.layers.len() * self.d)])
    }

    /// Before the target reads `t` tokens from position `pos` on: where their features go
    pub(super) fn room(&mut self, g: &Gpu, pos: usize, t: usize) -> Result<()> {
        if self.next + self.kept != pos {
            // (the conversation resumed elsewhere)
            (self.base, self.next, self.kept, self.done) = (pos, pos, 0, 0);
        }
        self.settle(g)?;
        if self.kept + t > KEPT { self.flush(g) } else { Ok(()) }
    }

    pub(super) fn dst(&self) -> u64 {
        self.feat.ptr + (self.kept * self.row()) as u64
    }

    /// The target has read the `t` tokens
    pub(super) fn read(&mut self, t: usize) {
        self.kept += t;
    }

    /// Of the last `t` tokens read the first `keep` stay
    pub(super) fn keep(&mut self, keep: usize, t: usize) {
        self.kept -= t - keep;
        self.done = self.done.min(self.kept);
    }

    /// The `t` tokens the target is reading, their features complete, into the rings on the background stream `bg`, before it
    /// is known which of them stay: the others' slots are written again before a draft reads them
    pub(super) fn ahead(&mut self, g: &Gpu, bg: &crate::gpu::BgStream, t: usize) -> Result<()> {
        if self.done < self.kept || t > ROWS {
            return Ok(());
        }
        let feat = self.feat.ptr + (self.kept * self.row()) as u64;
        g.on_bg(bg, || self.context(g, feat, t, self.next + self.kept))?;
        g.record_bg(self.ahead_ev, bg)?;
        (self.done, self.pending) = (self.kept + t, true);
        Ok(())
    }

    /// The main stream goes on behind `ahead`
    fn settle(&mut self, g: &Gpu) -> Result<()> {
        if std::mem::take(&mut self.pending) { g.wait(self.ahead_ev, false) } else { Ok(()) }
    }

    /// where row `r` of a prompt's end goes
    pub(super) fn tail(&self, r: usize) -> u64 {
        self.tail.ptr + (r * self.row()) as u64
    }

    /// The features of a prompt's last `t` tokens are in `tail`, from position `at` on
    pub(super) fn prompt(&mut self, g: &Gpu, at: usize, t: usize) -> Result<()> {
        self.settle(g)?;
        if self.next + self.kept == at {
            self.flush(g)?;
        } else {
            (self.base, self.next) = (at, at);
        }
        (self.kept, self.done) = (0, 0);
        for r in (0..t).step_by(ROWS) {
            self.context(g, self.tail.ptr + (r * self.row()) as u64, ROWS.min(t - r), self.next + r)?;
        }
        self.advance(t);
        Ok(())
    }

    fn flush(&mut self, g: &Gpu) -> Result<()> {
        self.settle(g)?;
        for r in (self.done..self.kept).step_by(ROWS) {
            self.context(g, self.feat.ptr + (r * self.row()) as u64, ROWS.min(self.kept - r), self.next + r)?;
        }
        self.advance(self.kept);
        (self.kept, self.done) = (0, 0);
        Ok(())
    }

    /// The rings count `t` more rows
    fn advance(&mut self, t: usize) {
        self.next += t;
        self.base = self.base.max(self.next.saturating_sub(WINDOW));
    }

    /// t rows of features at `feat` into the rings, from position `pos` on
    fn context(&self, g: &Gpu, feat: u64, t: usize, pos: usize) -> Result<()> {
        let (d, z) = (self.d, self.stages.len());
        self.slices(g, feat, self.main_proj.k, self.main_proj.k, t)?;
        self.gemv(g, &self.main_proj, self.q.ptr, self.s.ptr, self.x.ptr, t, self.main_proj.k, d)?;
        self.norm_slices(g, self.x.ptr, d, d, &self.main_norm, t)?;
        self.gemv(g, &self.ctx_kv, self.q.ptr, self.s.ptr, self.y.ptr, t, d, z * HD)?;
        self.go(g, "ds_kv", (t as u32, z as u32, 1), HD as u32, 0, &[Arg::P(self.y.ptr), i(z * HD), Arg::P(self.kv_norm.ptr), Arg::P(self.rings.ptr), i(RING), i(pos), Arg::F(self.eps)])
    }

    fn slices(&self, g: &Gpu, x: u64, ldx: usize, k: usize, t: usize) -> Result<()> {
        self.go(g, "ds_slices", ((k as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(x), i(ldx), i(k), Arg::P(self.q.ptr), Arg::P(self.s.ptr)])
    }

    fn norm_slices(&self, g: &Gpu, x: u64, ldx: usize, k: usize, w: &Buf, t: usize) -> Result<()> {
        self.go(g, "ds_norm_slices", (t as u32, 1, 1), 1024, 0, &[Arg::P(x), i(ldx), i(k), Arg::P(w.ptr), Arg::P(self.q.ptr), Arg::P(self.s.ptr), Arg::F(self.eps)])
    }

    /// shared memory for `cols` columns of `k` values, where the products copy them there
    fn staged(&self, cols: usize, k: usize) -> u32 {
        if self.fp4 { (cols * (k / 8 + k / 128) * 4) as u32 } else { 0 }
    }

    /// y [t][ldy] = w x the columns at q / s; `of`: the inputs of all of w's groups of rows
    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, g: &Gpu, w: &W, q: u64, s: u64, y: u64, t: usize, of: usize, ldy: usize) -> Result<()> {
        self.go(g, "ds_gemv", (w.rows.div_ceil(16) as u32, 1, 1), 256, self.staged(2 * t, w.k), &[Arg::P(w.q.ptr), Arg::P(w.s.ptr), Arg::P(q), Arg::P(s), Arg::P(y), i(w.rows), i(w.k), i(t), i(of), i(ldy)])
    }

    /// (as the target's `hc_mixes`) h's mixes, beside what the main stream does until `post`
    fn mixes(&self, g: &Gpu, w: &[Buf; 3], out: u64, t: usize) -> Result<()> {
        g.record(self.fork, false)?;
        g.wait_aux(self.fork)?;
        g.set_aux(true);
        let r = self.mixes_on(g, w, out, t);
        g.set_aux(false);
        r?;
        g.record_aux(self.join)
    }

    fn mixes_on(&self, g: &Gpu, w: &[Buf; 3], out: u64, t: usize) -> Result<()> {
        let hcd = 4 * self.d;
        self.go(g, "hc_part", (25, t as u32, 8), 256, 0, &[Arg::P(w[0].ptr), Arg::P(self.h.ptr), Arg::P(self.part.ptr), i(hcd), Arg::I(8)])?;
        self.go(g, "hc_reduce_finish", (t as u32, 1, 1), 32, 0, &[Arg::P(self.part.ptr), Arg::P(out), Arg::P(w[1].ptr), Arg::P(w[2].ptr), i(hcd), Arg::I(8), Arg::F(self.eps), Arg::F(self.hc_eps), i(self.sinkhorn)])
    }

    /// h takes a sublayer's output `a`; x: the next one's normed input
    fn post(&self, g: &Gpu, a: &Buf, mix: u64, norm: &Buf, t: usize, fast: bool) -> Result<()> {
        g.wait(self.join, false)?;
        if fast && self.fp4 {
            return self.go_cl(g, "ablate_tail_cl", (8 * t as u32, 1, 1), 128, 0, &[Arg::P(self.h.ptr), Arg::P(a.ptr), Arg::P(0), Arg::P(mix), Arg::P(norm.ptr), Arg::P(self.x.ptr), Arg::P(0), i(self.d), Arg::F(self.eps)], 8);
        }
        self.go(g, "ablate_post_pre_norm_rows", (t as u32, 1, 1), 1024, 0, &[Arg::P(self.h.ptr), Arg::P(a.ptr), Arg::P(0), Arg::P(mix), Arg::P(norm.ptr), Arg::P(self.x.ptr), Arg::P(self.hx.ptr), i(self.d), Arg::F(self.eps)])
    }

    /// Guesses at the `GUESSES` tokens after `next`, the one at position `pos` (which the target has not read), whose
    /// embedding `embed` writes. `race`: 1 / temperature and the keys of their races, if they are drawn so. None: too little of the
    /// text before it is known.
    pub(super) fn draft(&mut self, g: &Gpu, pos: usize, next: u32, race: Race, embed: impl FnOnce(&mut [f32])) -> Result<Option<[Guess; GUESSES]>> {
        if self.next + self.kept != pos || pos == self.base {
            return Ok(None);
        }
        self.flush(g)?;
        self.enqueue(g, next, race, embed)?;
        g.sync()?;
        self.calls += 1;
        if self.calls % COUNT_EVERY == 0 {
            self.write_counts(g)?;
        }
        let (h, f) = (self.host.as_slice::<u32>(), self.host.as_slice::<f32>());
        Ok(Some(std::array::from_fn(|j| {
            if race.is_some() {
                let at = RACED + j * RACE_OUT;
                return Guess { tok: h[at], p: f[at + 1], below: 0.0, squares: 0.0 };
            }
            let (p, s) = (f[2 * j + 1], &f[BELOW + j * SUMS..][..SUMS]);
            let sum = |k: usize| s.iter().skip(k).step_by(2).sum::<f32>();
            Guess { tok: h[2 * j], p, below: sum(0) * p, squares: sum(1) * p * p }
        })))
    }

    /// LUMA_DSPARK_COUNTS: [[stage, expert, picks], ...], most first, as LUMA_ROUTE_COUNTS writes its file
    fn write_counts(&self, g: &Gpu) -> Result<()> {
        let Some((path, had, buf)) = &self.counts else { return Ok(()) };
        let new = g.download::<u32>(buf.ptr, had.len())?;
        let mut v: Vec<(usize, usize, u64)> = had.iter().zip(&new).enumerate().map(|(i, (a, &b))| (i / EXPERTS, i % EXPERTS, a + b as u64)).collect();
        v.sort_by(|a, b| b.2.cmp(&a.2));
        let mut tmp = path.clone().into_os_string();
        tmp.push(".tmp");
        if std::fs::write(&tmp, serde_json::to_vec(&v)?).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
        Ok(())
    }

    fn enqueue(&mut self, g: &Gpu, next: u32, race: Race, embed: impl FnOnce(&mut [f32])) -> Result<()> {
        let (d, t, tu, pos) = (self.d, GUESSES, GUESSES as u32, self.next);
        // (the last call's copies are done: it ended in a sync)
        let m = &self.markov_host[next as usize * RANK..(next as usize + 1) * RANK];
        self.host.as_mut_slice::<u16>()[64..64 + RANK].copy_from_slice(m);
        embed(&mut self.host.as_mut_slice::<f32>()[1024..1024 + d]);
        // a guess's row of `markov` (its id in the draft vocabulary) behind the blocks' results: first the newest token's, row v
        let n = self.v.div_ceil(PICKS);
        let prev = self.pick.ptr + (4 * RACE_PART * n) as u64;
        self.host.as_mut_slice::<i32>()[2 * GUESSES] = self.v as i32;
        // (read by a kernel: copies would queue for the copy engine behind the experts' uploads)
        let host = |b: usize| Arg::P(self.host_dev + b as u64);
        self.go(g, "ds_start", ((d as u32).div_ceil(256), tu, 1), 256, 0, &[host(4 * 1024), Arg::P(self.x0.ptr), Arg::P(self.h.ptr), i(d), host(2 * 64), at(&self.markov, self.v * RANK * 2), i(RANK / 2), host(4 * 2 * GUESSES), Arg::P(prev)])?;
        self.go(g, "hc_pre_rms_rows", (tu, 1, 1), 1024, 0, &[Arg::P(self.h.ptr), Arg::P(self.mix0.ptr), Arg::P(self.attn_norm.ptr), Arg::P(self.x.ptr), i(d), Arg::F(self.eps)])?;
        let (mix_a, mix_f) = (self.mix.ptr, self.mix.ptr + (ROWS * 24 * 4) as u64);
        let (q, s) = (self.q.ptr, self.s.ptr);
        static FAST_ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_DSPARK_FAST").is_ok_and(|v| v == "0"));
        let fast = !self.fp4 || *FAST_ON && self.d <= 5120 && 3 * 2 * self.inter >= t * EXPERTS && 3 * t * self.d <= self.y.bytes / 4;
        for (z, l) in self.stages.iter().enumerate() {
            let ring = self.rings.ptr + (z * RING * HD * 2) as u64;
            self.mixes(g, &l.hc_attn, mix_a, t)?;
            self.slices(g, self.x.ptr, d, d, t)?;
            self.gemv(g, &l.qkv, q, s, self.qkv.ptr, t, d, Q_RANK + HD)?;
            if fast {
                g.record(self.fork2, false)?;
                g.wait_aux(self.fork2)?;
                g.set_aux(true);
                let r = self.go(g, "ds_kv", (tu, 1, 1), HD as u32, 0, &[at(&self.qkv, Q_RANK * 4), i(Q_RANK + HD), at(&self.kv_norm, z * HD * 4), Arg::P(ring), i(RING), i(pos), Arg::F(self.eps)]);
                g.set_aux(false);
                r?;
                g.record_aux(self.join2)?;
                self.norm_slices(g, self.qkv.ptr, Q_RANK + HD, Q_RANK, &l.q_norm, t)?;
                self.gemv(g, &l.wq_b, q, s, self.qs.ptr, t, Q_RANK, HEADS * HD)?;
                g.wait(self.join2, false)?;
            } else {
                self.go(g, "ds_kv", (tu, 1, 1), HD as u32, 0, &[at(&self.qkv, Q_RANK * 4), i(Q_RANK + HD), at(&self.kv_norm, z * HD * 4), Arg::P(ring), i(RING), i(pos), Arg::F(self.eps)])?;
                self.norm_slices(g, self.qkv.ptr, Q_RANK + HD, Q_RANK, &l.q_norm, t)?;
                self.gemv(g, &l.wq_b, q, s, self.qs.ptr, t, Q_RANK, HEADS * HD)?;
            }
            self.go(g, "ds_attn", (tu, HEADS as u32, 1), HD as u32, 0, &[Arg::P(self.qs.ptr), Arg::P(ring), Arg::P(l.sink.ptr), Arg::P(q), Arg::P(s), i(RING), i(pos), i(self.base), i(t)])?;
            self.gemv(g, &l.wo_a, q, s, self.y.ptr, t, HEADS * HD, O_RANK)?;
            self.slices(g, self.y.ptr, O_RANK, O_RANK, t)?;
            self.gemv(g, &l.wo_b, q, s, self.a.ptr, t, O_RANK, d)?;
            self.post(g, &self.a, mix_a, &l.ffn_norm, t, fast)?;
            let (rows, inter) = (2 * self.inter, self.inter);
            let count = self.counts.as_ref().map_or(Arg::P(0), |c| at(&c.2, z * EXPERTS * 4));
            let sh = t * 3 * 2;
            if fast {
                self.slices(g, self.x.ptr, d, d, t)?;
                g.record(self.fork, false)?;
                g.wait_aux(self.fork)?;
                g.set_aux(true);
                let r = (|| -> Result<()> {
                    self.gemv(g, &l.sh_gu, q, s, self.y.ptr + (3 * rows * 4) as u64, t, d, 4 * rows)?;
                    g.record_aux(self.join2)?;
                    self.mixes_on(g, &l.hc_ffn, mix_f, t)
                })();
                g.set_aux(false);
                r?;
                g.record_aux(self.join)?;
                self.go(g, "ds_gate", (EXPERTS as u32, tu, 1), 256, 0, &[Arg::P(l.gate.ptr), Arg::P(self.x.ptr), Arg::P(self.y.ptr), i(EXPERTS), i(d)])?;
                self.go(g, "ds_route_plan", (1, 1, 1), 128 * tu, 0, &[Arg::P(self.y.ptr), Arg::P(l.bias.ptr), Arg::P(l.slot.ptr), Arg::P(self.sel.ptr), Arg::P(self.wts.ptr), count, i(EXPERTS), i(t), Arg::F(self.route_scale)])?;
                self.go(g, "ds_gate_up_dedup", (rows.div_ceil(16) as u32, 3 * tu, 1), 256, self.staged(2 * t, d), &[Arg::P(l.gu.q.ptr), Arg::P(l.gu.s.ptr), Arg::P(self.sel.ptr), Arg::P(q), Arg::P(s), Arg::P(self.y.ptr), i(rows), i(d), i(t)])?;
                g.wait(self.join2, false)?;
                self.go(g, "ds_glu", ((inter as u32).div_ceil(256), tu, 4), 256, 0, &[Arg::P(self.y.ptr), Arg::P(self.wts.ptr), Arg::P(q), Arg::P(s), i(inter), Arg::F(self.limit), i(t)])?;
                g.record(self.fork2, false)?;
                g.wait_aux(self.fork2)?;
                g.set_aux(true);
                let r = self.gemv(g, &l.sh_dn, q + (sh * inter / 2) as u64, s + (sh * inter / 32 * self.scale) as u64, self.a.ptr, t, inter, d);
                g.set_aux(false);
                r?;
                g.record_aux(self.join2)?;
                self.go(g, "ds_down_dedup", (d.div_ceil(16) as u32, 3 * tu, 1), 256, self.staged(2 * t, inter), &[Arg::P(l.dn.q.ptr), Arg::P(l.dn.s.ptr), Arg::P(self.sel.ptr), Arg::P(q), Arg::P(s), Arg::P(self.y.ptr), i(d), i(inter), i(t)])?;
                g.wait(self.join2, false)?;
                self.go(g, "ds_down_add", (d.div_ceil(256) as u32, tu, 1), 256, 0, &[Arg::P(self.y.ptr), Arg::P(self.a.ptr), i(d)])?;
            } else {
                self.mixes(g, &l.hc_ffn, mix_f, t)?;
                self.slices(g, self.x.ptr, d, d, t)?;
                self.go(g, "ds_gate", (EXPERTS as u32, tu, 1), 256, 0, &[Arg::P(l.gate.ptr), Arg::P(self.x.ptr), Arg::P(self.y.ptr), i(EXPERTS), i(d)])?;
                self.go(g, "ds_route", (tu, 1, 1), 128, 0, &[Arg::P(self.y.ptr), Arg::P(l.bias.ptr), Arg::P(l.slot.ptr), Arg::P(self.sel.ptr), Arg::P(self.wts.ptr), count, i(EXPERTS), Arg::F(self.route_scale)])?;
                // gate and up rows [t][3 picks, the shared expert][2 inter]
                self.go(g, "ds_gate_up", (rows.div_ceil(16) as u32, tu, 3), 256, self.staged(2, d), &[Arg::P(l.gu.q.ptr), Arg::P(l.gu.s.ptr), Arg::P(self.sel.ptr), Arg::P(q), Arg::P(s), Arg::P(self.y.ptr), i(rows), i(d)])?;
                self.gemv(g, &l.sh_gu, q, s, self.y.ptr + (3 * rows * 4) as u64, t, d, 4 * rows)?;
                self.go(g, "ds_glu", ((inter as u32).div_ceil(256), tu, 4), 256, 0, &[Arg::P(self.y.ptr), Arg::P(self.wts.ptr), Arg::P(q), Arg::P(s), i(inter), Arg::F(self.limit), i(t)])?;
                self.gemv(g, &l.sh_dn, q + (sh * inter / 2) as u64, s + (sh * inter / 32 * self.scale) as u64, self.a.ptr, t, inter, d)?;
                self.go(g, "ds_down", (d.div_ceil(16) as u32, tu, 1), 256, self.staged(6, inter), &[Arg::P(l.dn.q.ptr), Arg::P(l.dn.s.ptr), Arg::P(self.sel.ptr), Arg::P(q), Arg::P(s), Arg::P(self.a.ptr), i(d), i(inter)])?;
            }
            self.post(g, &self.a, mix_f, &l.next_norm, t, fast)?;
        }
        self.slices(g, self.x.ptr, d, d, t)?;
        self.gemv(g, &self.head, q, s, self.y.ptr, t, d, self.v)?;
        if let Some((inv_t, keys)) = race {
            for (j, &key) in keys.iter().enumerate() {
                self.go(g, "ds_race_blocks", (n as u32, 1, 1), 256, 0, &[at(&self.y, j * self.v * 4), Arg::P(self.markov_head.ptr), Arg::P(self.markov.ptr), Arg::P(prev), Arg::P(self.ids.ptr), Arg::F(inv_t), Arg::P(key), Arg::P(self.pick.ptr), i(self.v)])?;
                self.go(g, "ds_race_pick", (1, 1, 1), 1024, 0, &[Arg::P(self.pick.ptr), Arg::P(self.ids.ptr), i(n), Arg::P(key), at(&self.race_fit, j * 16 * 4), Arg::P(prev), Arg::P(self.host_dev + ((RACED + j * RACE_OUT) * 4) as u64)])?;
            }
        } else if fast {
            for j in 0..t {
                let p_in = prev + (4 * j) as u64;
                let p_out = prev + (4 * (j + 1)) as u64;
                let val_out = if j + 1 < t { at(&self.y, j * self.v * 4) } else { Arg::P(self.val.ptr) };
                self.go(g, "ds_pick_blocks", (n as u32, 1, 1), 256, 0, &[at(&self.y, j * self.v * 4), Arg::P(self.markov_head.ptr), Arg::P(self.markov.ptr), Arg::P(p_in), Arg::P(self.pick.ptr), i(self.v), val_out])?;
                self.go(g, "ds_pick", (1, 1, 1), 1024, 0, &[Arg::P(self.pick.ptr), Arg::P(self.ids.ptr), i(n), Arg::P(p_out), Arg::P(self.host_dev + (8 * j) as u64)])?;
                if j + 1 < t {
                    g.record(self.fork2, false)?;
                    g.wait_aux(self.fork2)?;
                    g.set_aux(true);
                    let r = self.go(g, "ds_below", (SUMS as u32 / 2, 1, 1), 1024, 0, &[val_out, Arg::P(self.ids.ptr), Arg::P(p_out), i(self.v), Arg::P(self.host_dev + ((BELOW + j * SUMS) * 4) as u64)]);
                    g.set_aux(false);
                    r?;
                    if j + 2 == t {
                        g.record_aux(self.join2)?;
                    }
                } else {
                    self.go(g, "ds_below", (SUMS as u32 / 2, 1, 1), 1024, 0, &[val_out, Arg::P(self.ids.ptr), Arg::P(p_out), i(self.v), Arg::P(self.host_dev + ((BELOW + j * SUMS) * 4) as u64)])?;
                    g.wait(self.join2, false)?;
                }
            }
        } else {
            for j in 0..t {
                self.go(g, "ds_pick_blocks", (n as u32, 1, 1), 256, 0, &[at(&self.y, j * self.v * 4), Arg::P(self.markov_head.ptr), Arg::P(self.markov.ptr), Arg::P(prev), Arg::P(self.pick.ptr), i(self.v), Arg::P(self.val.ptr)])?;
                self.go(g, "ds_pick", (1, 1, 1), 1024, 0, &[Arg::P(self.pick.ptr), Arg::P(self.ids.ptr), i(n), Arg::P(prev), Arg::P(self.host_dev + (8 * j) as u64)])?;
                self.go(g, "ds_below", (SUMS as u32 / 2, 1, 1), 1024, 0, &[Arg::P(self.val.ptr), Arg::P(self.ids.ptr), Arg::P(prev), i(self.v), Arg::P(self.host_dev + ((BELOW + j * SUMS) * 4) as u64)])?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_tells_how_sure_a_guess_is() {
        // a guess with the stretch 0.3 .. 0.8 of a model half sure of itself
        let g = Guess { tok: 5, p: 0.5, below: 0.3, squares: 0.3 };
        assert!(g.drawn(0, 0.55) > 0.7 && g.drawn(0, 0.05) < 0.3 && g.drawn(0, 0.99) < 0.35);
        // over all draws it is as likely as the draft model says
        let mean = (0..1000).map(|k| g.drawn(0, (k as f64 + 0.5) / 1000.0)).sum::<f32>() / 1000.0;
        assert!((mean - 0.5).abs() < 0.03, "{mean}");
        // one it is sure of stays sure
        let g = Guess { tok: 5, p: 0.9999, below: 0.0, squares: 0.9998 };
        assert!([0.0, 0.5, 0.999].iter().all(|&u| g.drawn(2, u) > 0.98));
    }

    /// LUMA_DSPARK's golden rows (golden.safetensors beside it, quant/dspark_golden.py), then what a call takes
    #[test]
    #[ignore]
    fn golden() {
        let dir = std::path::PathBuf::from(std::env::var("LUMA_DSPARK").expect("LUMA_DSPARK"));
        let g = Gpu::new(0).unwrap();
        let st = crate::safetensors::SafeTensors::open_file(&dir.join("golden.safetensors")).unwrap();
        let f = |k: &str| -> Vec<f32> { st.bytes(st.get(k).unwrap()).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() };
        let bf = |k: &str| -> Vec<f32> { st.bytes(st.get(k).unwrap()).chunks_exact(2).map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect() };
        let u = |k: &str| -> Vec<u32> { st.bytes(st.get(k).unwrap()).chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect() };
        let c = crate::model::Config { n_layers: 40, dim: 5120, hc: 4, head_dim: HD, n_heads: HEADS, vocab: 129280, eps: 1e-20, hc_eps: 1e-6, sinkhorn_iters: 20, ..Default::default() };
        let noise = f("noise");
        let used = g.mem_info().unwrap().0;
        let mut n = Dspark::load(&g, &c, &dir, |_, x| x.copy_from_slice(&noise)).unwrap();
        println!("{} MB of VRAM", (used - g.mem_info().unwrap().0) / 1_000_000);
        if n.words.is_some() {
            // other words in and out again: the rows are the pack's
            let bytes = |n: &Dspark| [&n.head.q, &n.head.s, &n.markov_head, &n.markov, &n.ids].map(|b| g.download::<u8>(b.ptr, b.bytes).unwrap());
            let (pack, rare) = (bytes(&n), n.words.as_ref().unwrap().order[n.v..n.v + 3000].to_vec());
            let t0 = std::time::Instant::now();
            n.words(&g, &rare).unwrap();
            println!("3000 words replaced: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            assert!(rare.iter().all(|t| n.words.as_ref().unwrap().rows.contains(t)) && bytes(&n)[0] != pack[0]);
            n.words(&g, &[]).unwrap();
            assert!(bytes(&n) == pack, "the pack's rows did not come back");
        }
        let (feats, tok, embed, ids, p) = (bf("feats"), u("tok"), f("embed"), u("ids3"), f("p3"));
        let (w, d) = (n.row() / 4, c.dim);
        // the window as a prompt's end, then one by one
        g.htod_sync(n.tail.ptr, &feats[..WINDOW * w]).unwrap();
        n.prompt(&g, 0, WINDOW).unwrap();
        let (mut same, mut off, mut all) = (0, 0f32, vec![]);
        for (r, &t) in tok.iter().enumerate() {
            let pos = WINDOW + r;
            n.room(&g, pos, 1).unwrap();
            g.htod_sync(n.dst(), &feats[pos * w..(pos + 1) * w]).unwrap();
            n.read(1);
            let got = n.draft(&g, pos + 1, t, None, |x| x.copy_from_slice(&embed[r * d..(r + 1) * d])).unwrap().unwrap();
            all.push(got.map(|x| (x.tok, x.p.to_bits())));
            if r < 4 {
                let kv = g.download::<u16>(n.rings.ptr + ((pos % RING) * HD * 2) as u64, HD).unwrap();
                let (e, s) = kv.iter().zip(&bf("kv0")[r * HD..]).fold((0f32, 0f32), |(e, s), (a, b)| (e + (half::bf16::from_bits(*a).to_f32() - b).powi(2), s + b * b));
                println!("row {r}: keys off by {:.4}; {got:?}, golden {:?} {:?}", (e / s).sqrt(), &ids[r * 3..r * 3 + 3], &p[r * 3..r * 3 + 3]);
            }
            let (val, voc) = (g.download::<f32>(n.val.ptr, n.v).unwrap(), g.download::<u32>(n.ids.ptr, n.v).unwrap());
            let m = val.iter().copied().fold(f32::MIN, f32::max) as f64;
            let (all, below, squares) = val.iter().zip(&voc).fold((0.0, 0.0, 0.0), |(a, b, s), (&v, &t)| { let e = (v as f64 - m).exp(); (a + e, b + if t < got[2].tok { e } else { 0.0 }, s + e * e) });
            assert!((below / all - got[2].below as f64).abs() < 1e-4 && (squares / all / all - got[2].squares as f64).abs() < 1e-4, "{:?}: below {}, squares {}", got[2], below / all, squares / all / all);
            for j in 0..3 {
                if got[j].tok != ids[r * 3 + j] {
                    break;
                }
                same += 1;
                off = off.max((got[j].p - p[r * 3 + j]).abs());
            }
        }
        println!("{same} of {} guesses as the reference's, probabilities within {off:.3}", 3 * tok.len());
        // the same rows again, each read ahead with two behind it that do not stay: the same guesses, bit for bit
        let bg = g.bg_stream().unwrap();
        g.htod_sync(n.tail.ptr, &feats[..WINDOW * w]).unwrap();
        n.prompt(&g, 0, WINDOW).unwrap();
        for (r, &t) in tok.iter().enumerate() {
            let pos = WINDOW + r;
            n.room(&g, pos, 3).unwrap();
            let rows = [pos, r, r + 7].map(|x| &feats[x * w..(x + 1) * w]).concat();
            g.htod_sync(n.dst(), &rows).unwrap();
            n.ahead(&g, &bg, 3).unwrap();
            assert_eq!(n.done, n.kept + 3, "row {r} was not read ahead");
            n.read(3);
            n.keep(1, 3);
            let got = n.draft(&g, pos + 1, t, None, |x| x.copy_from_slice(&embed[r * d..(r + 1) * d])).unwrap().unwrap();
            assert_eq!(got.map(|x| (x.tok, x.p.to_bits())), all[r], "row {r} read ahead");
        }
        let t0 = std::time::Instant::now();
        for k in 0..300 {
            let pos = WINDOW + tok.len() + 2 * k;
            n.room(&g, pos, 2).unwrap();
            n.read(2);
            n.draft(&g, pos + 2, tok[k % 32], None, |x| x.copy_from_slice(&embed[k % 32 * d..(k % 32 + 1) * d])).unwrap();
        }
        println!("two rows read and a draft: {:.3} ms", t0.elapsed().as_secs_f64() / 300.0 * 1e3);
        let t0 = std::time::Instant::now();
        for k in 0..300 {
            n.enqueue(&g, tok[k % 32], None, |x| x.copy_from_slice(&embed[k % 32 * d..(k % 32 + 1) * d])).unwrap();
            g.sync().unwrap();
        }
        println!("a draft alone: {:.3} ms", t0.elapsed().as_secs_f64() / 300.0 * 1e3);
        let t0 = std::time::Instant::now();
        for k in 0..300 {
            n.enqueue(&g, tok[k % 32], Some((1.0, [k as u64, 1, 2])), |x| x.copy_from_slice(&embed[k % 32 * d..(k % 32 + 1) * d])).unwrap();
            g.sync().unwrap();
        }
        println!("a draft by races alone: {:.3} ms", t0.elapsed().as_secs_f64() / 300.0 * 1e3);
        let mut enq = 0f64;
        for k in 0..300 {
            let t0 = std::time::Instant::now();
            n.enqueue(&g, tok[k % 32], None, |x| x.copy_from_slice(&embed[k % 32 * d..(k % 32 + 1) * d])).unwrap();
            enq += t0.elapsed().as_secs_f64();
            g.sync().unwrap();
        }
        println!("of it the launches: {:.3} ms", enq / 300.0 * 1e3);
        let t0 = std::time::Instant::now();
        for _ in 0..1000 {
            n.go(&g, "ds_kv", (1, 1, 1), HD as u32, 0, &[at(&n.qkv, Q_RANK * 4), i(Q_RANK + HD), Arg::P(n.kv_norm.ptr), Arg::P(n.rings.ptr), i(RING), i(0), Arg::F(n.eps)]).unwrap();
            g.sync().unwrap();
        }
        let empty = t0.elapsed().as_secs_f64() * 1e3;
        *n.prof.borrow_mut() = Some(HashMap::new());
        for k in 0..100 {
            n.enqueue(&g, tok[k % 32], None, |x| x.copy_from_slice(&embed[k % 32 * d..(k % 32 + 1) * d])).unwrap();
        }
        let mut rows: Vec<_> = n.prof.take().unwrap().into_iter().collect();
        rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        println!("one small launch and a sync: {empty:.1} us; each kernel alone, less that, us a call x launches a draft:");
        rows.iter().for_each(|((k, grid), (us, c))| println!("  {k:28} {grid:?}: {:.1} x {} = {:.1}", us / *c as f64 - empty, c / 100, (us / *c as f64 - empty) * *c as f64 / 100.0));
        assert!(same * 10 >= 9 * 3 * tok.len(), "{same} guesses as the reference's");
    }
}
