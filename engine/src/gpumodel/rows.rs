//! What a decode pass runs on one GPU: `Kit` (its kernels and GEMV scratch), `Rows` (the device buffers of up to PASS_T
//! rows) and `Run` (a pass over the layers' dense half). GPU0's several-token passes use them with whole matrices
//! (pass.rs), LUMA_SPLIT on every GPU with that GPU's part (shard.rs).
use super::*;
use crate::server::draft::PASS_T;

#[derive(Clone, Copy)]
pub(super) struct Kit<'a> {
    pub g: &'a Gpu,
    pub k: &'a HashMap<&'static str, Kernel>,
    pub c: &'a crate::model::Config,
    /// `GpuModel::m1s`, `m1r`
    pub m1s: &'a [(Buf, Buf)],
    pub m1r: Option<&'a [(Buf, Buf); 2]>,
    /// scratch of the FP8-activation GEMVs (0: none run here)
    pub actq: u64,
}

pub(super) fn i(v: usize) -> Arg {
    Arg::I(v as i32)
}

/// The split-K attention's kernel for `t` rows of `nh` heads and the heads of its blocks. More heads a block are faster for
/// several rows, but a card of three has 24 heads (the same bits either way).
fn tile_kernel(nh: usize, t: usize) -> (&'static str, usize) {
    if t == 1 || nh % 16 != 0 { ("sparse_attn_tile", 8) } else { ("sparse_attn_tile_rows", 16) }
}

impl Kit<'_> {
    /// `gemv_rows_t` on the main or (`side`) the side stream
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv_rows_on(&self, side: bool, w: &DMat, r0: usize, n: usize, x: u64, y: u64, t: usize) -> Result<()> {
        if let Some(m1) = &w.m1 {
            anyhow::ensure!(r0 == 0 && n == w.rows && m1.batch == 1 && !side, "EXL3 dense: whole single matrices on main / aux only (rows {r0}+{n} of {})", w.rows);
            if t > 1 {
                return self.m1_gemv_rows(w.buf.ptr, m1, 1, 0, x, m1.k, 0, y, m1.n, 0, t, false);
            }
            return self.m1_gemv(w, m1, 1, 0, x, 0, y, false);
        }
        let launch = |k: Kernel, grid: (u32, u32, u32), block: u32, args: &[Arg]| if side { self.g.launch_side(k, grid, block, 0, args) } else { self.g.launch(k, grid, block, 0, args) };
        if let Some((hi, sc, d)) = &w.q6 {
            let k = w.cols;
            let sk = n < 2048;
            let (lo, hi, sc, d) = (w.buf.ptr + (r0 * k / 2) as u64, hi.ptr + (r0 * k / 4) as u64, sc.ptr + (r0 * k / 16) as u64, d.ptr + (r0 * k / 256 * 2) as u64);
            // below 2K rows one block per row (split k), as for Q8; else 4 warps of 2 rows
            let grid = ((n as u32).div_ceil(if sk { 1 } else { 8 }), 1, 1);
            if t == 1 {
                // one token: the T = 1 kernels (fewer registers, same arithmetic)
                let kn = if sk { "gemv_q6p_sk1" } else { "gemv_q6p1" };
                return launch(self.k[kn], grid, 128, &[Arg::P(lo), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(k as i32), Arg::P(hi), Arg::P(sc), Arg::P(d)]);
            }
            return launch(
                self.k[if sk { "gemv_q6p_sk" } else { "gemv_q6p" }],
                grid,
                128,
                &[Arg::P(lo), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(n as i32), Arg::P(hi), Arg::P(sc), Arg::P(d)],
            );
        }
        let kname = match w.ty {
            GType::Q8_0 if w.q8r => "gemv_q8r",
            GType::Q8_0 => "gemv_q8_0",
            GType::F16 => "gemv_f16",
            GType::BF16 => "gemv_bf16",
            GType::F32 => "gemv_f32",
            // [from lxe/dsx 75581c5] converted from an F16 copy (the Engram projections; checkpoint FP8
            // quantizes activations): gemv_f16's exact arithmetic (bit-identical to the F16 path, which takes its
            // 4-rows-per-block kernel from 2048 rows up)
            GType::Fp8B32 if !w.act_fp8 => {
                anyhow::ensure!(n >= 2048, "gemv_fp8b32_o: {n} rows (gemv_f16 would split k below 2048)");
                "gemv_fp8b32_o"
            }
            GType::Fp8B32 => "gemv_fp8b32",
            GType::Q2_0 => "gemv_q2_0",
            GType::Ptq1_0 => "gemv_ptq1_0",
            GType::Q2K => "gemv_q2_k",
            GType::Iq3Xxs => "gemv_iq3_xxs",
            GType::Iq4Nl => "gemv_iq4_nl",
            GType::Iq4Xs => "gemv_iq4_xs",
            GType::Q3K => "gemv_q3_k",
            GType::Q5K => "gemv_q5_k",
            t => bail!("no GPU gemv for {t:?}"),
        };
        let (wp, sp, _) = w.ptrs(r0);
        let x = if w.act_fp8 {
            // actq is main-stream scratch
            anyhow::ensure!(self.actq != 0 && !side && !self.g.on_aux(), "FP8-activation gemv off the main stream");
            self.g.launch(self.k["fake_fp8_copy"], ((((t * w.cols) / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(self.actq), Arg::I((t * w.cols) as i32)])?;
            self.actq
        } else {
            x
        };
        let cols = w.cols as i32;
        // few rows: one block per row with the warps splitting k (measured faster below ~2K rows)
        let sk = n < 2048 && matches!(kname, "gemv_q8r" | "gemv_f16" | "gemv_bf16" | "gemv_f32");
        let kname = if sk { match kname { "gemv_q8r" => "gemv_q8r_sk", "gemv_f16" => "gemv_f16_sk", "gemv_bf16" => "gemv_bf16_sk", _ => "gemv_f32_sk" } } else { kname };
        let per_block = if sk { 1 } else if kname == "gemv_q8r4" { 16 } else { 4 };
        // one token: the T = 1 kernels (fewer registers, same arithmetic)
        let kname = match kname {
            "gemv_f16" if t == 1 => "gemv_f16_1",
            "gemv_fp8b32_o" if t == 1 => "gemv_fp8b32_o1",
            "gemv_f16_sk" if t == 1 => "gemv_f16_sk1",
            "gemv_bf16_sk" if t == 1 => "gemv_bf16_sk1",
            // (one warp per row: measured slower than gemv_q8r for o_b's 8192 inputs, faster up to 5120)
            "gemv_q8r" if t == 1 && cols <= 5120 => "gemv_q8r1",
            "gemv_q8r_sk" if t == 1 => "gemv_q8r_sk1",
            _ => kname,
        };
        launch(
            self.k[kname],
            ((n as u32).div_ceil(per_block), 1, 1),
            128,
            &[Arg::P(wp), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(cols), Arg::I(t as i32), Arg::I(cols), Arg::I(n as i32), Arg::P(sp)],
        )
    }

    /// EXL3 dense, one token: y [batch][n] = matrix b on x + b * xstride (f32 elements), b < batch, in one
    /// launch (m1f_gemv_12): matrix b at w.buf + b * stride, or `w1` (a second DMat's buffer) for b = 1 when nonzero;
    /// `round`: bf16-rounded outputs (wo_a's)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn m1_gemv(&self, w: &DMat, m1: &M1Dense, batch: usize, w1: u64, x: u64, xstride: usize, y: u64, round: bool) -> Result<()> {
        let (s, groups) = (m1.splits(batch), m1.k / 256);
        let (part, cnt) = &self.m1s[self.g.on_aux() as usize];
        anyhow::ensure!(batch * s * m1.n * 4 <= M1_PART && batch * m1.n / 128 <= M1_CNT, "EXL3 dense scratch: {batch} x {s} x {}", m1.n);
        let smem = (4 * 256 * groups.div_ceil(s)) as u32;
        let grid = ((s * m1.n / 128) as u32, batch as u32, 1);
        let args = [
            Arg::P(w.buf.ptr),
            Arg::P(m1.stride() as u64),
            Arg::P(w1),
            Arg::P(x),
            Arg::I(xstride as i32),
            Arg::P(y),
            Arg::I(m1.k as i32),
            Arg::I(m1.n as i32),
            Arg::I(s as i32),
            Arg::P(part.ptr),
            Arg::P(cnt.ptr),
            Arg::I(round as i32),
        ];
        // LUMA_OLD_M1F=1: the unpipelined kernel; LUMA_M1F_EF=0 disables sm_100+ L2::evict_first (m1f_gemv_12_ef)
        static OLD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LUMA_OLD_M1F").is_some());
        static EF_ENV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_M1F_EF").is_ok_and(|v| v == "0"));
        let kn = match (m1.k2, *OLD, self.g.arch >= 100 && *EF_ENV) {
            (10, _, true) => "m1f_gemv_10_ef",
            (10, _, false) => "m1f_gemv_10",
            (12, true, _) => "m1f_gemv_12_old",
            (12, false, true) => "m1f_gemv_12_ef",
            (12, false, false) => "m1f_gemv_12",
            _ => unreachable!("m1_gemv: unsupported dense k2={}", m1.k2),
        };
        self.g.launch(self.k[kn], grid, 128, smem, &args)
    }

    /// `m1_gemv` on `t` (<= PASS_T) input rows at once (m1f_gemv_rows_12): each weight is decoded once; each row's output
    /// equals `m1_gemv` on that row (the same splits, the same sums in the same order). Row r of matrix b: input at
    /// x + b * xbstride + r * ldx, output at y + b * ybstride + r * ldy (f32 elements)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn m1_gemv_rows(&self, wbase: u64, m1: &M1Dense, batch: usize, w1: u64, x: u64, ldx: usize, xbstride: usize, y: u64, ldy: usize, ybstride: usize, t: usize, round: bool) -> Result<()> {
        let Some((part, cnt)) = self.m1r.as_ref().map(|r| &r[self.g.on_aux() as usize]) else { bail!("EXL3 dense rows: no scratch") };
        let (s, groups) = (m1.splits(batch), m1.k / 256);
        anyhow::ensure!((1..=PASS_T).contains(&t) && m1.k2 == 12 && batch * s * t * m1.n * 4 <= part.bytes && batch * m1.n / 128 <= M1_CNT, "EXL3 dense rows: {batch} x {s} x {t} x {}, K2 {}", m1.n, m1.k2);
        let smem = (t * 4 * 256 * groups.div_ceil(s)) as u32;
        let i = |v: usize| Arg::I(v as i32);
        let args = [Arg::P(wbase), Arg::P(m1.stride() as u64), Arg::P(w1), Arg::P(x), i(ldx), i(xbstride), Arg::P(y), i(ldy), i(ybstride), i(m1.k), i(m1.n), i(s), i(t), Arg::P(part.ptr), Arg::P(cnt.ptr), Arg::I(round as i32)];
        static OLD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LUMA_OLD_M1F").is_some());
        static EF_ENV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_M1F_EF").is_ok_and(|v| v == "0"));
        let kn = if *OLD {
            "m1f_gemv_rows_12"
        } else {
            match (t, self.g.arch >= 100 && *EF_ENV) {
                (2, true) => "m1f_gemv_rows_12_t2_ef",
                (2, false) => "m1f_gemv_rows_12_t2",
                (3, true) => "m1f_gemv_rows_12_t3_ef",
                (3, false) => "m1f_gemv_rows_12_t3",
                (4, true) => "m1f_gemv_rows_12_t4_ef",
                (4, false) => "m1f_gemv_rows_12_t4",
                _ => "m1f_gemv_rows_12",
            }
        };
        self.g.launch(self.k[kn], ((s * m1.n / 128) as u32, batch as u32, 1), 128, smem, &args)
    }

    /// the small-T attention's split-K partials of `nh` heads into `part`; the number of splits. A pass has
    /// extra window rows in `new_rows`, addressed by indices starting at `w`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sparse_attn_tiles(&self, part: u64, nh: usize, t: usize, q: u64, win: u64, win_idx: u64, w: usize, comp: u64, comp_idx: u64, k: usize, new_rows: u64) -> Result<usize> {
        let hd = self.c.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let s = (w + k).div_ceil(32);
        anyhow::ensure!(s <= ATTN_SPLITS, "attention over {} rows: more than {ATTN_SPLITS} tiles", w + k);
        let args = [Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(part), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale), Arg::P(new_rows)];
        let (kn, heads) = tile_kernel(nh, t);
        anyhow::ensure!(nh % heads == 0, "attention of {nh} heads");
        self.g.launch(self.k[kn], (t as u32, (nh / heads) as u32, s as u32), 32 * heads as u32, (33280 + 2048 * heads) as u32, &args)?;
        Ok(s)
    }

    /// indexer_score on int8 tensor cores: `rows` query rows (codes / units) against the first `n` keys (codes, units).
    /// LUMA_IDX_QP (default 8) query pairs per block share its staged keys (idx_qp)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn idx_score_i8(&self, qc: u64, qu: u64, (kc, ku): (u64, u64), w: u64, score: u64, nvis: u64, n: usize, rows: usize) -> Result<()> {
        static IDX_OPT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_OPT").is_ok_and(|v| v == "0"));
        if rows == 1 && *IDX_OPT {
            return self.g.launch(self.k["indexer_score_i8_1"], ((n as u32).div_ceil(64), 1, 1), 128, 0, &[Arg::P(qc), Arg::P(qu), Arg::P(kc), Arg::P(ku), Arg::P(w), Arg::P(score), Arg::P(nvis), Arg::I(n as i32), Arg::P(0), Arg::P(0)]);
        }
        let qp = idx_qp().min(rows.div_ceil(2)).max(1);
        self.g.launch(self.k["indexer_score_i8"], ((n as u32).div_ceil(64), (rows.div_ceil(2 * qp)) as u32, 1), 128, 0, &[Arg::P(qc), Arg::P(qu), Arg::P(kc), Arg::P(ku), Arg::P(w), Arg::P(score), Arg::P(nvis), Arg::I(n as i32), Arg::I(rows as i32), Arg::P(0), Arg::P(0), Arg::I(qp as i32)])
    }

    /// [DS-P22] LUMA_PF_IDX_CLEAN: dense prefill indexer_score_i8 with cand_block=8 keep_mask block skipping for decoder index layers.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn idx_score_i8_mask(&self, qc: u64, qu: u64, (kc, ku): (u64, u64), w: u64, score: u64, nvis: u64, n: usize, rows: usize, keep_mask: u64, nbmax: usize) -> Result<()> {
        let qp = idx_qp().min(rows.div_ceil(2)).max(1);
        self.g.launch(
            self.k["indexer_score_i8_mask"],
            ((n as u32).div_ceil(64), (rows.div_ceil(2 * qp)) as u32, 1),
            128,
            0,
            &[Arg::P(qc), Arg::P(qu), Arg::P(kc), Arg::P(ku), Arg::P(w), Arg::P(score), Arg::P(nvis), Arg::I(n as i32), Arg::I(rows as i32), Arg::P(keep_mask), Arg::I(nbmax as i32), Arg::I(qp as i32)],
        )
    }

    /// `t` rows through the whole of `w`
    pub(super) fn gemv(&self, w: &DMat, x: u64, y: u64, t: usize) -> Result<()> {
        self.gemv_rows_on(false, w, 0, w.rows, x, y, t)
    }

    pub(super) fn rms_rows(&self, x: u64, w: &Buf, out: u64, n: usize, rows: usize, round: bool) -> Result<()> {
        self.g.launch(self.k["rmsnorm"], (rows as u32, 1, 1), 1024, 0, &[Arg::P(x), Arg::P(w.ptr), Arg::P(out), i(n), i(n), i(n), Arg::F(self.c.eps), Arg::I(round as i32)])
    }

    /// the shared expert's gate and up for `t` rows into `g_ptr` / `u_ptr` (= g_ptr + t rows): with the EXL3 dense half one
    /// launch for both (the same input), else two GEMVs
    pub(super) fn shared_gate_up(&self, gate: &DMat, up: &DMat, x: u64, g_ptr: u64, u_ptr: u64, t: usize) -> Result<()> {
        if let (Some(mg), Some(mu)) = (&gate.m1, &up.m1) {
            anyhow::ensure!(u_ptr == g_ptr + (t * mg.n * 4) as u64 && (mg.k, mg.n, mg.k2) == (mu.k, mu.n, mu.k2), "EXL3 shared expert: gate / up layout");
            if t > 1 {
                return self.m1_gemv_rows(gate.buf.ptr, mg, 2, up.buf.ptr, x, mg.k, 0, g_ptr, mg.n, t * mg.n, t, false);
            }
            return self.m1_gemv(gate, mg, 2, up.buf.ptr, x, 0, g_ptr, false);
        }
        self.gemv(gate, x, g_ptr, t)?;
        self.gemv(up, x, u_ptr, t)
    }
}

/// Device buffers of up to PASS_T rows: what a step has one of, for the heads and groups one GPU computes
pub(super) struct Rows {
    pub h: Buf,
    pub x: Buf,
    pub a: Buf,
    pub mix_a: Buf,
    pub mix_f: Buf,
    pub qr: Buf,
    pub q: Buf,
    pub kv: Buf,
    pub o: Buf,
    pub r: Buf,
    pub lat: Buf,
    /// new index keys, f32
    pub ik: Buf,
    /// the pair compressors' kv and score rows, [layer in `pairs`][1 + PASS_T][hd]: row 0 the half carried into the pass
    pub ck: Buf,
    pub cs: Buf,
    pub pairs: Vec<usize>,
    pub iq: Buf,
    pub iq_codes: (Buf, Buf),
    pub iw: Buf,
    pub score: Buf,
    pub keep: Buf,
    pub scratch: Buf,
    pub comp_idx: Buf,
    pub logits: Buf,
    /// i32 [PASS_T][W] window rows, then the rows' compressed-row counts at ratio 1, then at ratio 2
    pub tab: Buf,
    /// Engram rows [Engram layer][PASS_T][..] and their projections
    pub eng: Buf,
    pub eng_kv: Buf,
    /// the lookahead's router logits
    pub la: Buf,
    /// Current layer's new KV rows [PASS_T][hd], then each layer's undo rows [layers][PASS_T][hd].
    /// The FFN join waits for pass_ring_store before the next layer reuses the first PASS_T rows.
    pub win: Buf,
    /// device address of every layer's window buffer (pass_ring_undo)
    pub rings: Buf,
}

impl Rows {
    /// The bytes of the indexer's (score, keep, scratch) for contexts of `max_ctx`
    pub fn index_bytes(c: &crate::model::Config, max_ctx: usize) -> [usize; 3] {
        [PASS_T * max_ctx * 4, PASS_T * max_ctx.div_ceil(c.cand_block), topk_scratch_bytes(c, max_ctx, PASS_T)]
    }

    /// `groups`: `wo_a`'s groups this GPU computes (their heads); `eng_n`: f32s of one token's Engram rows,
    /// `eng_layers`: Engram layers whose projections have room at once
    #[allow(clippy::too_many_arguments)]
    pub fn new(g: &Gpu, c: &crate::model::Config, layers: &[DLayer], groups: std::ops::Range<usize>, (score, keep, scratch): (Buf, Buf, Buf), logits: Buf, (eng_n, eng_layers): (usize, usize), rings: Buf) -> Result<Rows> {
        let (t, d, hd) = (PASS_T, c.dim, c.head_dim);
        let f = |n: usize| g.alloc(n * 4);
        let hq = c.n_heads / c.o_groups * groups.len() * hd;
        let pairs: Vec<usize> = (0..c.n_layers).filter(|&l| layers[l].comp_state.is_some()).collect();
        Ok(Rows {
            h: f(t * c.hc * d)?,
            x: f(t * d)?,
            a: f(t * d)?,
            mix_a: f(t * 24)?,
            mix_f: f(t * 24)?,
            qr: f(t * c.q_lora)?,
            q: f(t * hq)?,
            kv: f(t * hd)?,
            o: f(t * hq)?,
            r: f(t * groups.len() * c.o_lora)?,
            lat: f(t * hd)?,
            ik: f(t * c.idx_dim)?,
            ck: f(pairs.len().max(1) * (t + 1) * hd)?,
            cs: f(pairs.len().max(1) * (t + 1) * hd)?,
            pairs,
            iq: f(t * c.idx_heads * c.idx_dim)?,
            iq_codes: (g.alloc(t * c.idx_heads * c.idx_dim)?, f(t * c.idx_heads * c.idx_dim / 32)?),
            iw: f(t * c.idx_heads)?,
            score,
            keep,
            scratch,
            comp_idx: f(t * c.idx_topk)?,
            logits,
            tab: f(t * (c.window + 2))?,
            eng: f((t * eng_n).max(1))?,
            eng_kv: f((eng_layers * t * (c.hc + 1) * d).max(1))?,
            la: f(t * c.n_experts)?,
            win: g.alloc((1 + c.n_layers) * t * hd * 2)?,
            rings,
        })
    }
}

/// A layer's matrices that LUMA_SPLIT cuts, one GPU's part
pub(super) struct Cut {
    pub q_b: DMat,
    pub o_a: DMat,
    pub o_b: DMat,
    pub sh_gate: DMat,
    pub sh_up: DMat,
    pub sh_down: DMat,
}

/// as `GpuModel`'s
#[derive(Clone, Copy)]
pub(super) struct Events {
    pub fork: crate::gpu::Event,
    pub mix: crate::gpu::Event,
    pub iq: crate::gpu::Event,
    pub kv: crate::gpu::Event,
}

/// What a layer leaves for later ones: the layers whose compressed rows and index keys are read, and how many rows
#[derive(Clone, Copy)]
pub(super) struct Carry {
    pub comp_src: usize,
    pub idxk_src: usize,
    pub topk_k: usize,
}

/// A pass of `t` rows from position `p0` through the dense half on one GPU. It launches the kernels a step launches, on the
/// same streams, each for all rows. Compressed rows and index keys go behind the p0 / ratio there are.
pub(super) struct Run<'a> {
    pub kit: Kit<'a>,
    pub m: &'a Model,
    /// this GPU's weights and caches
    pub layers: &'a [DLayer],
    /// the split matrices where `layers` holds them whole
    pub cut: Option<&'a [Cut]>,
    pub groups: std::ops::Range<usize>,
    pub r: &'a Rows,
    pub attn_part: u64,
    pub tmp2: u64,
    pub freqs: (u64, u64),
    pub topk: &'a crate::topk::TopK,
    pub ev: Events,
    pub p0: usize,
    pub t: usize,
}

impl Run<'_> {
    fn aux<R>(&self, f: impl FnOnce() -> Result<R>) -> Result<R> {
        self.kit.g.set_aux(true);
        let r = f();
        self.kit.g.set_aux(false);
        r
    }

    /// the aux stream waits for the main stream's work so far
    pub fn aux_fork(&self) -> Result<()> {
        self.kit.g.record(self.ev.fork, false)?;
        self.kit.g.wait_aux(self.ev.fork)
    }

    /// the main stream waits for the sublayer's mixes
    pub fn join(&self) -> Result<()> {
        self.kit.g.wait(self.ev.mix, false)
    }

    fn freqs(&self, li: usize) -> u64 {
        if self.m.layers[li].ratio > 0 { self.freqs.1 } else { self.freqs.0 }
    }

    /// (aux stream) as `hc_mixes`
    fn mixes(&self, li: usize, ffn: bool) -> Result<()> {
        let (Kit { g, k, c, .. }, t, p, l) = (self.kit, self.t, self.r, &self.layers[li]);
        let (fnw, out) = if ffn { (&l.hc_ffn, p.mix_f.ptr) } else { (&l.hc_attn, p.mix_a.ptr) };
        let (part, hcd) = (self.tmp2 + HC_PART_OFF, c.hc * c.dim);
        g.launch(k["hc_part"], (25, t as u32, 8), 256, 0, &[Arg::P(fnw.0.buf.ptr), Arg::P(p.h.ptr), Arg::P(part), i(hcd), Arg::I(8)])?;
        g.launch(k["hc_reduce_finish"], (t as u32, 1, 1), 32, 0, &[Arg::P(part), Arg::P(out), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), i(hcd), Arg::I(8), Arg::F(c.eps), Arg::F(c.hc_eps), i(c.sinkhorn_iters)])?;
        g.record_aux(self.ev.mix)
    }

    /// Behind the attention, on the aux stream: the layer's KV rows into the window, the FFN half's mixes
    pub fn ffn_side(&self, li: usize) -> Result<()> {
        let (Kit { g, k, c, .. }, p) = (self.kit, self.r);
        self.aux_fork()?;
        self.aux(|| {
            g.launch(k["pass_ring_store"], (self.t as u32, 1, 1), 128, 0, &[Arg::P(self.layers[li].window.ptr), Arg::P(p.win.ptr), i(c.window), i(c.head_dim), i(self.p0), i((li + 1) * PASS_T)])?;
            self.mixes(li, true)
        })
    }

    /// x: layer `li`'s normed attention input, where the previous layer's tail did not leave it
    pub fn attn_input(&self, li: usize) -> Result<()> {
        let (Kit { g, k, c, .. }, p) = (self.kit, self.r);
        g.launch(k["hc_pre_rms_rows"], (self.t as u32, 1, 1), 1024, 0, &[Arg::P(p.h.ptr), Arg::P(p.mix_f.ptr), Arg::P(self.layers[li].attn_norm.ptr), Arg::P(p.x.ptr), i(c.dim), Arg::F(c.eps)])
    }

    /// x -> a, as `GpuModel::attention`: with a part of the groups, their share of the sum `wo_b` makes
    pub fn attention(&self, li: usize, carry: &mut Carry) -> Result<()> {
        let (kit, t, p, p0) = (self.kit, self.t, self.r, self.p0);
        let Kit { g, k, c, .. } = kit;
        let (hd, w) = (c.head_dim, c.window);
        let gh = c.n_heads / c.o_groups;
        let (nh, h0) = (gh * self.groups.len(), gh * self.groups.start);
        let compressed = self.m.layers[li].ratio > 0;
        let long = compressed && c.index_sources.contains(&li);
        self.aux_fork()?;
        if !long {
            self.aux(|| self.mixes(li, false))?;
        }
        let l = &self.layers[li];
        let (q_b, o_a, o_b) = self.cut.map_or((&l.q_b, &l.o_a, &l.o_b), |c| (&c[li].q_b, &c[li].o_a, &c[li].o_b));
        kit.gemv(&l.q_a, p.x.ptr, p.qr.ptr, t)?;
        kit.rms_rows(p.qr.ptr, &l.q_a_norm, p.qr.ptr, c.q_lora, t, true)?;
        if long {
            // the indexer's queries, a launch per row as a step's
            let (id, ih) = (c.idx_dim, c.idx_heads);
            kit.gemv(l.idx_q_b.as_ref().unwrap(), p.qr.ptr, p.iq.ptr, t)?;
            let nb = ih * (id / 32);
            for j in 0..t {
                g.launch(k["rope_mxfp4_codes"], ((nb as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(p.iq.ptr + (j * ih * id * 4) as u64), Arg::P(self.freqs.1), i(ih), i(id), i(c.rope_dim), i(p0 + j), Arg::P(p.iq_codes.0.ptr + (j * ih * id) as u64), Arg::P(p.iq_codes.1.ptr + (j * nb * 4) as u64)])?;
            }
            g.record(self.ev.iq, false)?;
        }
        let kcomp = self.aux(|| self.kv(li, !long, carry))?;
        g.record_aux(self.ev.kv)?;
        if long {
            self.aux(|| {
                if li == c.cand_layer {
                    let (rows, nb) = self.scores(li);
                    self.topk.blocks(g, &rows, c.cand_block, c.cand_blocks, p.keep.ptr, nb, p.scratch.ptr)?;
                }
                self.mixes(li, false)
            })?;
        }
        let f = self.freqs(li);
        kit.gemv(q_b, p.qr.ptr, p.q.ptr, t)?;
        g.launch(k["rope"], (((nh * c.rope_dim / 2) as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(p.q.ptr), Arg::P(f), i(nh), i(hd), i(c.rope_dim), i(nh * hd), i(p0), Arg::I(0)])?;
        if long {
            self.kv_rows(li)?;
        }
        g.wait(self.ev.kv, false)?;
        let comp = if kcomp > 0 { self.layers[carry.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
        let s = kit.sparse_attn_tiles(self.attn_part, nh, t, p.q.ptr, l.window.ptr, p.tab.ptr, w, comp, p.comp_idx.ptr, kcomp, p.win.ptr)?;
        g.launch(k["sparse_attn_merge_rf_rows"], (t as u32, nh as u32, 1), hd as u32, 0, &[Arg::P(self.attn_part), i(s), Arg::P(l.sinks.ptr + (4 * h0) as u64), Arg::P(p.o.ptr), i(nh), i(hd), Arg::P(f), i(c.rope_dim), i(p0), Arg::I(1)])?;
        let (m1, gsz) = (o_a.m1.as_ref().unwrap(), gh * hd);
        anyhow::ensure!(m1.k == gsz && m1.n == c.o_lora && m1.batch == self.groups.len(), "EXL3 wo_a: {} x {} x {}", m1.batch, m1.k, m1.n);
        if t == 1 {
            kit.m1_gemv(o_a, m1, m1.batch, 0, p.o.ptr, gsz, p.r.ptr, true)?;
        } else {
            kit.m1_gemv_rows(o_a.buf.ptr, m1, m1.batch, 0, p.o.ptr, nh * hd, gsz, p.r.ptr, m1.batch * c.o_lora, c.o_lora, t, true)?;
        }
        kit.gemv(o_b, p.r.ptr, p.a.ptr, t)?;
        self.join()
    }

    /// Stage the current layer's rows separately; the original window is still needed for attention.
    fn kv_rows(&self, li: usize) -> Result<()> {
        let (Kit { g, k, c, .. }, p, l) = (self.kit, self.r, &self.layers[li]);
        self.kit.gemv(&l.kv, p.x.ptr, p.kv.ptr, self.t)?;
        g.launch(k["kv_finish_rows"], (self.t as u32, 1, 1), 1024, 0, &[Arg::P(p.kv.ptr), Arg::P(l.kv_norm.ptr), i(c.head_dim), Arg::F(c.eps), Arg::P(self.freqs(li)), i(c.rope_dim), i(self.p0), Arg::P(p.win.ptr)])
    }

    /// (aux stream) as `attn_kv`: the KV rows (`kv`), the compressor and the indexer; the compressed rows each row reads
    fn kv(&self, li: usize, kv: bool, carry: &mut Carry) -> Result<usize> {
        if kv {
            self.kv_rows(li)?;
        }
        let ratio = self.m.layers[li].ratio;
        if ratio == 0 {
            return Ok(0);
        }
        let (kit, t, p, p0, l) = (self.kit, self.t, self.r, self.p0, &self.layers[li]);
        let Kit { g, k, c, .. } = kit;
        let hd = c.head_dim;
        let row = (hd * 4) as u64;
        // new compressed rows, the first at position `at`
        let (mut new, at) = (0, p0 / ratio * ratio);
        if c.kv_sources.contains(&li) {
            let norm = l.comp_norm.as_ref().unwrap();
            if ratio == 1 {
                kit.gemv(l.comp_kv.as_ref().unwrap(), p.x.ptr, p.lat.ptr, t)?;
                kit.rms_rows(p.lat.ptr, norm, p.lat.ptr, hd, t, false)?;
                new = t;
            } else {
                let n = p.pairs.iter().position(|&x| x == li).unwrap();
                let at = (n * (PASS_T + 1)) as u64 * row;
                let (ck, cs) = (p.ck.ptr + at, p.cs.ptr + at);
                kit.gemv(l.comp_kv.as_ref().unwrap(), p.x.ptr, ck + row, t)?;
                kit.gemv(l.comp_gate.as_ref().unwrap(), p.x.ptr, cs + row, t)?;
                let half = p0 % 2;
                if half == 1 {
                    let (ks, ss) = l.comp_state.as_ref().unwrap();
                    g.dtod(ck, ks.ptr, hd * 4)?;
                    g.dtod(cs, ss.ptr, hd * 4)?;
                }
                new = (half + t) / 2;
                for n in 0..new {
                    let o = (1 - half + 2 * n) as u64 * row;
                    g.launch(k["compress_pool_norm"], (1, 1, 1), hd as u32, 0, &[Arg::P(ck + o), Arg::P(cs + o), Arg::P(norm.ptr), Arg::P(p.lat.ptr + n as u64 * row), Arg::I(2), i(hd), Arg::F(c.eps)])?;
                }
            }
            carry.comp_src = li;
        }
        if c.index_sources.contains(&li) {
            self.indexer(li, new, at, carry)?;
        }
        for n in 0..new {
            let dst = l.comp_cache.as_ref().unwrap().ptr + ((p0 / ratio + n) * comp_row_bytes(hd)) as u64;
            g.launch(k["rope_store_fp4_e4m3"], (1, 1, 1), hd as u32, 0, &[Arg::P(p.lat.ptr + n as u64 * row), Arg::P(self.freqs.1), Arg::P(dst), i(hd), i(c.rope_dim), i(at + n * ratio)])?;
        }
        Ok(carry.topk_k)
    }

    /// layer `li`'s score rows and candidate blocks a row
    fn scores(&self, li: usize) -> (crate::topk::Rows, usize) {
        let (c, p, ratio) = (self.kit.c, self.r, self.m.layers[li].ratio);
        let n = (self.p0 + self.t) / ratio;
        let ns = p.tab.ptr + (4 * PASS_T * (c.window + ratio - 1)) as u64;
        (crate::topk::Rows { scores: p.score.ptr, lds: n, rows: self.t, ns, n_max: n }, n.div_ceil(c.cand_block))
    }

    /// (aux stream) as `indexer`; `new` index keys, the first at position `at`
    fn indexer(&self, li: usize, new: usize, at: usize, carry: &mut Carry) -> Result<()> {
        let (kit, t, p, l) = (self.kit, self.t, self.r, &self.layers[li]);
        let Kit { g, k, c, .. } = kit;
        let (id, ih, ratio) = (c.idx_dim, c.idx_heads, self.m.layers[li].ratio);
        if c.kv_sources.contains(&li) {
            if new > 0 {
                kit.gemv(l.idx_k.as_ref().unwrap(), p.lat.ptr, p.ik.ptr, new)?;
            }
            for j in 0..new {
                let (n, norm, (kc, ku)) = (self.p0 / ratio + j, l.idx_k_norm.as_ref().unwrap().ptr, l.idx_codes.as_ref().map(|(a, b)| (a.ptr, b.ptr)).unwrap());
                g.launch(k["idx_k_finish"], (1, 1, 1), id as u32, 0, &[Arg::P(p.ik.ptr + (j * id * 4) as u64), Arg::P(norm), Arg::P(self.freqs.1), i(id), i(c.rope_dim), Arg::F(c.eps), i(at + j * ratio), Arg::P(kc + (n * id) as u64), Arg::P(ku + (n * id / 32 * 4) as u64)])?;
            }
            carry.idxk_src = li;
        }
        kit.gemv(l.idx_proj.as_ref().unwrap(), p.x.ptr, p.iw.ptr, t)?;
        let scale = (id as f32).powf(-0.5) * (ih as f32).powf(-0.5);
        g.launch(k["scale_bf16"], (((t * ih) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(p.iw.ptr), i(t * ih), Arg::F(scale)])?;
        g.wait_aux(self.ev.iq)?;
        let (rows, nb) = self.scores(li);
        let (n, qc, qu) = (rows.n_max, p.iq_codes.0.ptr, p.iq_codes.1.ptr);
        let keys = self.layers[carry.idxk_src].idx_codes.as_ref().map(|(a, b)| (a.ptr, b.ptr)).unwrap();
        // past the candidate layer only the kept blocks' keys (the others count as -inf either way)
        let mask = if li > c.cand_layer { p.keep.ptr } else { 0 };
        if mask != 0 && nb > c.cand_blocks {
            kit.idx_score_i8_mask(qc, qu, keys, p.iw.ptr, p.score.ptr, rows.ns, n, t, mask, nb)?;
        } else {
            kit.idx_score_i8(qc, qu, keys, p.iw.ptr, p.score.ptr, rows.ns, n, t)?;
        }
        // Attention takes its row stride from k. Before the index fills, use the last row's width
        // and let topk pad the shorter rows with -1, just like missing slots in the window.
        let k = c.idx_topk.min(n);
        self.topk.topk(g, &rows, k, mask, nb, c.cand_block, p.comp_idx.ptr, k, p.scratch.ptr)?;
        carry.topk_k = k;
        Ok(())
    }

    /// Only the first `keep` of the pass's rows count: the ring slots of the dropped ones as they were (the first one's is
    /// written again before anything reads it), and the pair compressors' carried halves
    pub fn keep(&self, keep: usize) -> Result<()> {
        let (Kit { g, k, c, .. }, p, hd) = (self.kit, self.r, self.kit.c.head_dim);
        if keep + 1 < self.t {
            g.launch(k["pass_ring_undo"], ((self.t - keep - 1) as u32, c.n_layers as u32, 1), 128, 0, &[Arg::P(p.rings.ptr), Arg::P(p.win.ptr), i(c.window), i(hd), i(self.p0), i(PASS_T), i(keep + 1)])?;
        }
        if (self.p0 + keep) % 2 == 1 {
            // the kept last token is the first half of a pair
            for (n, &li) in p.pairs.iter().enumerate() {
                let (ks, ss) = self.layers[li].comp_state.as_ref().unwrap();
                let at = ((n * (PASS_T + 1) + keep) * hd * 4) as u64;
                g.dtod(ks.ptr, p.ck.ptr + at, hd * 4)?;
                g.dtod(ss.ptr, p.cs.ptr + at, hd * 4)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// whatever the number of cards, the attention's blocks hold all heads of each
    #[test]
    fn every_head_has_a_block() {
        for of in 1..=4 {
            for card in 0..of {
                let nh = 8 * (8 * (card + 1) / of - 8 * card / of);
                for t in 1..=PASS_T {
                    assert_eq!(nh % tile_kernel(nh, t).1, 0, "card {card} of {of}, {t} rows");
                }
            }
        }
    }
}
