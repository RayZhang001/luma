//! The dense half's prefill passes on one card: products on the tensor cores of a layer's matrices, and the parts of the
//! attention, the indexer and the shared expert over a pass of rows. What a pass appends to the caches is written where the
//! caller says; the row counts stay with the model.
use super::*;

/// One card as the dense half's passes use it: GPU0, or an expert GPU under LUMA_PF_ROWS
pub(super) struct Dense<'a> {
    pub m: &'a Model,
    pub g: &'a Gpu,
    pub k: &'a HashMap<&'static str, crate::gpu::Kernel>,
    /// the RoPE frequencies, plain and for compressed positions
    pub freqs: &'a (Buf, Buf),
    pub topk: &'a crate::topk::TopK,
    /// LUMA_PF_IDX_FP4's kernels, where the card has them
    pub idx_fp4: Option<(crate::gpu::Kernel, crate::gpu::Kernel)>,
    /// `PrefillBufs::h` holds bf16
    pub hb: bool,
}

/// A layer's weights: the whole matrices, and `s` for the rest (norms, mixes, router, compressor, indexer)
#[derive(Clone, Copy)]
pub(super) struct LayerW<'a> {
    pub s: &'a DLayer,
    pub q_a: &'a DMat,
    pub q_b: &'a DMat,
    pub kv: &'a DMat,
    pub o_a: &'a DMat,
    pub o_b: &'a DMat,
    pub gate: &'a DMat,
    pub up: &'a DMat,
    pub down: &'a DMat,
}

impl<'a> From<&'a DLayer> for LayerW<'a> {
    fn from(l: &'a DLayer) -> Self {
        LayerW { s: l, q_a: &l.q_a, q_b: &l.q_b, kv: &l.kv, o_a: &l.o_a, o_b: &l.o_b, gate: &l.sh_gate, up: &l.sh_up, down: &l.sh_down }
    }
}

/// Pre-dequantized F16 pointers inside pb.w16 for all dense matrices of one layer's attention passes.
pub(super) struct AttnW16 {
    q_a: u64,
    q_b: u64,
    kv: u64,
    o_a: Vec<u64>,
    o_b: u64,
    comp_kv: u64,
    comp_gate: u64,
    idx_k: u64,
    idx_q_b: u64,
    idx_proj: u64,
}

/// The compressed latents a pass made, in `PrefillBufs::lat`: how many, their positions first + i * step (and, without
/// LUMA_PF_IDX_CLEAN, listed)
#[derive(Default)]
pub(super) struct Latents {
    pub n: usize,
    lin: (i32, i32),
    pos: Vec<i32>,
}

/// The rows whose compressed rows `Dense::indexer` picks: chunk rows r0..r0 + n of a chunk of `tn` from position p0 on, the
/// attention's input at `x`; `keys`: the codes and units of the layer's index keys
#[derive(Clone, Copy)]
pub(super) struct Queries {
    pub x: u64,
    pub r0: usize,
    pub n: usize,
    pub tn: usize,
    pub p0: usize,
    pub keys: (u64, u64),
}

/// What `Dense::attend` reads besides q: chunk rows r0..r0 + n of the window, and the compressed rows at `comp` (0: none)
#[derive(Clone, Copy)]
pub(super) struct Attend {
    pub r0: usize,
    pub n: usize,
    pub comp: u64,
    pub compressed: bool,
    pub q_bf16: bool,
}

impl Dense<'_> {
    pub(super) fn h_row(&self, pb: &PrefillBufs, t: usize) -> u64 {
        pb.h.ptr + (t * self.m.cfg.hc * self.m.cfg.dim * if self.hb { 2 } else { 4 }) as u64
    }
    /// kernel `f32_h`, or its form for a bf16 `pb.h`
    pub(super) fn hk(&self, f32_h: &'static str, bf16_h: &'static str) -> crate::gpu::Kernel {
        self.k[if self.hb { bf16_h } else { f32_h }]
    }
    fn fake_fp8(&self, x: u64, n: usize) -> Result<()> {
        self.g.launch(self.k["fake_fp8"], ((n as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::I(n as i32)])
    }
    fn fake_fp4(&self, x: u64, n: usize, block: usize, e4m3s: bool) -> Result<()> {
        self.g.launch(self.k["fake_fp4"], ((n as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::I(n as i32), Arg::I(block as i32), Arg::I(e4m3s as i32)])
    }

    /// out f16 [rows][cols] = a weight of type `ty` (dequant_f16's ids): eight values per thread and 16-byte stores
    /// (dequant_f16_x8, the same per-element code, so identical values); LUMA_DQ_OLD=1: one value per thread.
    pub(super) fn dequant16(&self, ty: i32, w: u64, scale: u64, out: u64, rows: usize, cols: usize) -> Result<()> {
        static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let args = [Arg::I(ty), Arg::P(w), Arg::P(scale), Arg::P(out), Arg::I(rows as i32), Arg::I(cols as i32)];
        let grid = (((cols / 8) as u32).div_ceil(256), rows as u32, 1);
        let short = [Arg::P(w), Arg::P(out), Arg::I(rows as i32), Arg::I(cols as i32)];
        if *OLD.get_or_init(|| std::env::var_os("LUMA_DQ_OLD").is_some()) {
            self.g.launch(self.k["dequant_f16"], ((cols as u32).div_ceil(256), rows as u32, 1), 256, 0, &args)
        } else if ty == GType::Q2_0 as u32 as i32 && cols % 64 == 0 {
            self.g.launch(self.k["dequant_q2_0_x8"], grid, 256, 0, &short)
        } else if ty == GType::Ptq1_0 as u32 as i32 && cols % 128 == 0 {
            self.g.launch(self.k["dequant_ptq1_0_x8"], grid, 256, 0, &short)
        } else if cols % 8 == 0 {
            self.g.launch(self.k["dequant_f16_x8"], grid, 256, 0, &args)
        } else {
            self.g.launch(self.k["dequant_f16"], ((cols as u32).div_ceil(256), rows as u32, 1), 256, 0, &args)
        }
    }

    /// y[n][w.rows] = x[n][w.cols] . W^T through f16 tensor cores (W dequantized into pb.w16 first)
    pub(super) fn gemm(&self, pb: &PrefillBufs, w: &DMat, x: u64, y: u64, n: usize) -> Result<()> {
        if let Some(m1) = &w.m1 {
            anyhow::ensure!(m1.batch == 1, "EXL3 dense: gemm on a batch of {}", m1.batch);
            return self.gemm_m1(pb, w, m1, 0, x, w.cols, y, w.rows, n);
        }
        if w.q6.is_some() {
            return self.gemm_q6(pb, w, 0, w.rows, w.cols, x, w.cols, y, w.rows, n);
        }
        let (wp, sp, id) = w.ptrs(0);
        self.gemm_raw(pb, id, wp, sp, w.rows, w.cols, w.act_fp8, x, y, n)
    }

    /// [DS-P46] GPU0 prefill GEMM: uses CUBLAS_COMPUTE_16F into `scratch` + `qwp_f16_f32` when `use_f16` is true
    /// and `scratch` does not alias `y` and fits `n * out * 2` bytes; otherwise standard FP32-acc `gemm_f16`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_pf_f16(&self, pb: &PrefillBufs, use_f16: bool, scratch: u64, x: u64, w: u64, y: u64, n: usize, k: usize, out: usize, ldy: usize) -> Result<()> {
        if use_f16 && y != pb.tmp.ptr && n * out * 2 <= pb.tmp.bytes {
            self.g.gemm_f16h_c16(x, w, scratch, n, k, out, out)?;
            self.g.launch(self.k["qwp_f16_f32"], ((out as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(scratch), Arg::I(out as i32), Arg::P(y), Arg::I(ldy as i32), Arg::I(out as i32)])
        } else {
            self.g.gemm_f16(x, w, y, n, k, out, ldy)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_pf_f16_bg(&self, s: &crate::gpu::BgStream, use_f16: bool, scratch: u64, x: u64, w: u64, y: u64, n: usize, k: usize, out: usize, ldy: usize) -> Result<()> {
        if use_f16 {
            self.g.gemm_f16h_c16_bg(s, x, w, scratch, n, k, out, out)?;
            self.g.launch_bg(s, self.k["qwp_f16_f32"], ((out as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(scratch), Arg::I(out as i32), Arg::P(y), Arg::I(ldy as i32), Arg::I(out as i32)])
        } else {
            self.g.gemm_f16_bg(s, x, w, y, n, k, out, ldy)
        }
    }


    /// Fused f16-acc GEMM + T16 post-Hadamard epilogue: skips `qwp_f16_f32` when `use_f16 && pf_f16_direct()`.
    /// Bit-exact to `gemm_pf_f16` + `t16_post_ld[_v4]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_pf_t16_post(&self, pb: &PrefillBufs, use_f16: bool, x: u64, w: u64, y: u64, ldy: usize, svh: u64, n: usize, k: usize, nn: usize, v4_ok: bool) -> Result<()> {
        let wgrid = (((nn / 128 * n) as u32).div_ceil(4), 1, 1);
        if use_f16 && pf_f16_direct() && y != pb.tmp.ptr && n * nn * 2 <= pb.tmp.bytes {
            self.g.gemm_f16h_c16(x, w, pb.tmp.ptr, n, k, nn, nn)?;
            let post_k = if v4_ok && ldy % 4 == 0 && y % 16 == 0 { "t16_post_ld_f16_v4" } else { "t16_post_ld_f16" };
            return self.g.launch(self.k[post_k], wgrid, 128, 0, &[Arg::P(pb.tmp.ptr), Arg::P(y), Arg::I(ldy as i32), Arg::P(svh), Arg::I(nn as i32), Arg::I(n as i32)]);
        }
        self.gemm_pf_f16(pb, use_f16, pb.tmp.ptr, x, w, y, n, k, nn, ldy)?;
        let post_k = if v4_ok && ldy % 4 == 0 && y % 16 == 0 { "t16_post_ld_v4" } else { "t16_post_ld" };
        self.g.launch(self.k[post_k], wgrid, 128, 0, &[Arg::P(y), Arg::I(ldy as i32), Arg::P(svh), Arg::I(nn as i32), Arg::I(n as i32)])
    }

    /// EXL3 dense matrix `idx` of w's batch: y[n][ldy] = x[n][ldx] (cols 0..k) . W^T (f16 inputs, as the
    /// f16 path). `pack_k`: "pack_t16_pre" (raw), "pack_t16_pre_fp8" (fused fake_fp8), or "pack_t16_pre_bf16" (fused round_bf16).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_m1_pack(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, idx: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, pack_k: &str) -> Result<()> {
        let k = m1.k;
        let g = &self.g;
        let nn = m1.n;
        let base = w.buf.ptr + (idx * m1.stride()) as u64;
        let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
        g.launch(self.k[pack_k], wgrid(k), 128, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
        let kn = if pf_once_dq() && m1.k2 == 12 { "dequant_m1x_f16_opt" } else { "dequant_m1x_f16" };
        g.launch(self.k[kn], ((k as u32).div_ceil(512), (nn / 16) as u32, 1), 512, 0, &[Arg::I(m1.k2 as i32), Arg::P(base), Arg::P(pb.w16.ptr), Arg::I(nn as i32), Arg::I(k as i32)])?;
        self.gemm_pf_t16_post(pb, ds_pf_fp16_acc() >= 2, pb.act16.ptr, pb.w16.ptr, y, ldy, base + tb + 2 * k as u64, n, k, nn, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_m1(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, idx: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        let k = m1.k;
        if pf_t16_fuse() && k % 128 == 0 {
            return self.gemm_m1_pack(pb, w, m1, idx, x, ldx, y, ldy, n, "pack_t16_pre");
        }
        self.g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
        self.gemm_m1_f16(pb, w, m1, idx, pb.act16.ptr, y, ldy, n)
    }

    /// Pre-dequantized EXL3 dense GEMM with explicit fused pack kernel (`pack_t16_pre_fp8` / `pack_t16_pre_bf16`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_w16_m1_pack(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, idx: usize, w16: u64, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, pack_k: &str) -> Result<()> {
        let g = &self.g;
        let (k, nn) = (m1.k, m1.n);
        let base = w.buf.ptr + (idx * m1.stride()) as u64;
        let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
        g.launch(self.k[pack_k], wgrid(k), 128, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
        self.gemm_pf_t16_post(pb, ds_pf_fp16_acc() >= 2, pb.act16.ptr, w16, y, ldy, base + tb + 2 * k as u64, n, k, nn, true)
    }

    /// Dequantize an EXL3 dense matrix (batch entry `idx`) to int8 codes at `dst`
    pub(super) fn dequant_dmat_i8(&self, w: &DMat, idx: usize, dst: u64) -> Result<()> {
        let m1 = w.m1.as_ref().unwrap();
        let base = w.buf.ptr + (idx * m1.stride()) as u64;
        let kn = if m1.k2 == 12 { "dequant_m1x_i8_opt" } else { "dequant_m1x_i8" };
        self.g.launch(self.k[kn], ((m1.k as u32).div_ceil(512), (m1.n / 16) as u32, 1), 512, 0, &[Arg::I(m1.k2 as i32), Arg::P(base), Arg::P(dst), Arg::I(m1.n as i32), Arg::I(m1.k as i32)])
    }

    /// As `dequant_dmat_f16`, or to int8 codes where `dense_i8` runs the matrix in int8
    pub(super) fn dequant_dmat(&self, w: &DMat, idx: usize, dst: u64, bit: u8) -> Result<()> {
        if dense_i8(w, bit) { self.dequant_dmat_i8(w, idx, dst) } else { self.dequant_dmat_f16(w, idx, dst) }
    }

    /// LUMA_PF_M1_I8: x[n][ldx] times the EXL3 dense matrix `idx` of w's batch on the int8 tensor cores: `w8` its int8 codes
    /// (dequant_dmat_i8; None: dequantized into pb.w16 here), `pack` the kernel that makes x int8 (its rounding and type).
    /// The int32 products pass through pb.tmp in slices of rows that stay in L2.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_m1_i8(&self, pb: &PrefillBufs, w: &DMat, idx: usize, w8: Option<u64>, pack: &str, x: u64, ldx: usize, out: DenseOut, n: usize) -> Result<()> {
        let g = &self.g;
        let m1 = w.m1.as_ref().unwrap();
        let (k, nn) = (m1.k, m1.n);
        let base = w.buf.ptr + (idx * m1.stride()) as u64;
        let suh = base + crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let svh = suh + 2 * k as u64;
        let w8 = match w8 {
            Some(p) => p,
            None => {
                self.dequant_dmat_i8(w, idx, pb.w16.ptr)?;
                pb.w16.ptr
            }
        };
        let (xq, sc) = (pb.act16.ptr, pb.act16.ptr + (pb.sub * k) as u64);
        let warps = [1, 2, 4].map(|t| (k / 128).div_ceil(t)).into_iter().find(|&w| w <= 20).unwrap();
        g.launch(self.k[pack], (n as u32, 1, 1), 32 * warps as u32, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(xq), Arg::P(suh), Arg::P(sc), Arg::I(k as i32)])?;
        const SLICE: usize = 72 << 20;
        let rows = (SLICE.min(pb.tmp.bytes) / (nn * 4)).max(4);
        let rows = 1usize << rows.ilog2();
        for r0 in (0..n).step_by(rows) {
            let nr = rows.min(n - r0);
            // (gemm_i8 takes multiples of 4 rows: those past n multiply what act16 holds, and nobody reads them)
            g.gemm_i8(xq + (r0 * k) as u64, w8, pb.tmp.ptr, nr.next_multiple_of(4), k, nn, nn)?;
            let grid = (((nn / 128 * nr) as u32).div_ceil(4), 1, 1);
            let scr = sc + (r0 * 4) as u64;
            match out {
                DenseOut::F32 { y, ldy } => {
                    g.launch(self.k["t16_post_ld_i8_v4"], grid, 128, 0, &[Arg::P(pb.tmp.ptr), Arg::P(scr), Arg::P(y + (r0 * ldy * 4) as u64), Arg::I(ldy as i32), Arg::P(svh), Arg::I(nn as i32), Arg::I(nr as i32)])?;
                }
                DenseOut::Q { y, ldy, pos, compressed } => {
                    let (f, c) = (if compressed { &self.freqs.1 } else { &self.freqs.0 }, &self.m.cfg);
                    g.launch(
                        self.k["q_post_rope_i8"],
                        grid,
                        128,
                        0,
                        &[Arg::P(pb.tmp.ptr), Arg::P(scr), Arg::I(nn as i32), Arg::P(svh), Arg::P(f.ptr), Arg::P(pos + (r0 * 4) as u64), Arg::P(y + (r0 * ldy * 2) as u64), Arg::I(nr as i32), Arg::I(nn as i32), Arg::I(ldy as i32), Arg::I(c.head_dim as i32), Arg::I(c.rope_dim as i32)],
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Dequantize one DMat (or batch entry `idx` of an EXL3 dense batch) to F16 at `dst`.
    pub(super) fn dequant_dmat_f16(&self, w: &DMat, idx: usize, dst: u64) -> Result<()> {
        let g = &self.g;
        if let Some(m1) = &w.m1 {
            let (k, nn) = (m1.k, m1.n);
            let base = w.buf.ptr + (idx * m1.stride()) as u64;
            let kn = if pf_once_dq() && m1.k2 == 12 { "dequant_m1x_f16_opt" } else { "dequant_m1x_f16" };
            return g.launch(self.k[kn], ((k as u32).div_ceil(512), (nn / 16) as u32, 1), 512, 0, &[Arg::I(m1.k2 as i32), Arg::P(base), Arg::P(dst), Arg::I(nn as i32), Arg::I(k as i32)]);
        }
        if let Some((hi, sc, d)) = &w.q6 {
            let kk = w.cols;
            return g.launch(self.k["dequant_q6p_f16"], ((kk as u32).div_ceil(256), w.rows as u32, 1), 256, 0, &[Arg::P(w.buf.ptr), Arg::P(hi.ptr), Arg::P(sc.ptr), Arg::P(d.ptr), Arg::P(dst), Arg::I(w.rows as i32), Arg::I(kk as i32)]);
        }
        let (wp, sp, id) = w.ptrs(0);
        self.dequant16(id, wp, sp, dst, w.rows, w.cols)
    }

    /// GEMM using a pre-dequantized F16 weight matrix at `w16` (does not touch pb.w16).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_w16(&self, pb: &PrefillBufs, w: &DMat, idx: usize, w16: u64, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        let g = &self.g;
        if let Some(m1) = &w.m1 {
            let (k, nn) = (m1.k, m1.n);
            let base = w.buf.ptr + (idx * m1.stride()) as u64;
            let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
            let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
            if pf_t16_fuse() && k % 128 == 0 {
                g.launch(self.k["pack_t16_pre"], wgrid(k), 128, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
            } else {
                g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
                g.launch(self.k["t16_pre"], wgrid(k), 128, 0, &[Arg::P(pb.act16.ptr), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
            }
            return self.gemm_pf_t16_post(pb, ds_pf_fp16_acc() >= 2, pb.act16.ptr, w16, y, ldy, base + tb + 2 * k as u64, n, k, nn, pf_t16_fuse());
        }
        let mut xin = x;
        if w.act_fp8 {
            let nx = n * w.cols;
            g.launch(self.k["fake_fp8_copy"], ((nx as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(pb.tmp.ptr), Arg::I(nx as i32)])?;
            xin = pb.tmp.ptr;
        }
        if ldx == w.cols {
            let nx = n * w.cols;
            g.launch(self.k["to_f16"], ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xin), Arg::P(pb.act16.ptr), Arg::I(nx as i32)])?;
        } else {
            g.launch(self.k["pack_f16"], ((w.cols as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(xin), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(w.cols as i32)])?;
        }
        self.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.act16.ptr, w16, y, n, w.cols, w.rows, ldy)
    }

    /// LUMA_PF_Q_BF16: q_b's GEMM from a pre-dequantized f16 weight (`w16`) with the fused q epilogue (f16 output ->
    /// t16 post -> forward RoPE -> bf16 q). Same pack_t16_pre and GEMM as `gemm_w16`, same bits.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_w16_q_bf16(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, w16: u64, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, pos: u64, compressed: bool) -> Result<()> {
        let g = &self.g;
        let (k, nn) = (m1.k, m1.n);
        let base = w.buf.ptr;
        let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
        g.launch(self.k["pack_t16_pre"], wgrid(k), 128, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
        g.gemm_f16h_c16(pb.act16.ptr, w16, pb.tmp.ptr, n, k, nn, nn)?;
        self.q_post_rope_bf16(w, m1, pb.tmp.ptr, y, ldy, n, pos, compressed)
    }

    /// LUMA_PF_Q_BF16: q_b's GEMM without `LUMA_PF_ONCE_DQ` (dequantizes the layer's matrix into pb.w16 first), with
    /// the same fused q epilogue. Same sequence as `gemm_m1_pack`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_m1_q_bf16(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, pos: u64, compressed: bool) -> Result<()> {
        let g = &self.g;
        let (k, nn) = (m1.k, m1.n);
        let base = w.buf.ptr;
        let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
        g.launch(self.k["pack_t16_pre"], wgrid(k), 128, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
        let kn = if pf_once_dq() && m1.k2 == 12 { "dequant_m1x_f16_opt" } else { "dequant_m1x_f16" };
        g.launch(self.k[kn], ((k as u32).div_ceil(512), (nn / 16) as u32, 1), 512, 0, &[Arg::I(m1.k2 as i32), Arg::P(base), Arg::P(pb.w16.ptr), Arg::I(nn as i32), Arg::I(k as i32)])?;
        g.gemm_f16h_c16(pb.act16.ptr, pb.w16.ptr, pb.tmp.ptr, n, k, nn, nn)?;
        self.q_post_rope_bf16(w, m1, pb.tmp.ptr, y, ldy, n, pos, compressed)
    }

    /// LUMA_PF_Q_BF16: `qwp_f16_f32` + `t16_post_ld_v4` + forward `rope_pos` + bf16 pack in one kernel.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn q_post_rope_bf16(&self, w: &DMat, m1: &M1Dense, scratch: u64, y: u64, ldy: usize, n: usize, pos: u64, compressed: bool) -> Result<()> {
        let (k, nn) = (m1.k, m1.n);
        let svh = w.buf.ptr + crate::t16::trellis_bytes(m1.k2, k, nn) as u64 + 2 * k as u64;
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        let c = &self.m.cfg;
        let grid = ((n * (nn >> 7)) as u32).div_ceil(4);
        self.g.launch(self.k["q_post_rope_bf16"], (grid, 1, 1), 128, 0, &[
            Arg::P(scratch), Arg::I(nn as i32), Arg::P(svh), Arg::P(f.ptr), Arg::P(pos),
            Arg::P(y), Arg::I(n as i32), Arg::I(nn as i32), Arg::I(ldy as i32), Arg::I(c.head_dim as i32), Arg::I(c.rope_dim as i32),
        ])
    }

    /// EXL3 dense matrix `idx` of w's batch on f16 inputs a16 [n][k] (transformed in place):
    /// y = had128(had128(a16 * suh) @ W_inner) * svh as T16's prefill does it (t16_pre, gemm_f16 on W_inner^T from
    /// dequant_m1x_f16, t16_post with y's row stride)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_m1_f16(&self, pb: &PrefillBufs, w: &DMat, m1: &M1Dense, idx: usize, a16: u64, y: u64, ldy: usize, n: usize) -> Result<()> {
        let g = &self.g;
        let (k, nn) = (m1.k, m1.n);
        let base = w.buf.ptr + (idx * m1.stride()) as u64;
        let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
        let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
        g.launch(self.k["t16_pre"], wgrid(k), 128, 0, &[Arg::P(a16), Arg::P(a16), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
        let kn = if pf_once_dq() && m1.k2 == 12 { "dequant_m1x_f16_opt" } else { "dequant_m1x_f16" };
        g.launch(self.k[kn], ((k as u32).div_ceil(512), (nn / 16) as u32, 1), 512, 0, &[Arg::I(m1.k2 as i32), Arg::P(base), Arg::P(pb.w16.ptr), Arg::I(nn as i32), Arg::I(k as i32)])?;
        self.gemm_pf_t16_post(pb, ds_pf_fp16_acc() >= 2, a16, pb.w16.ptr, y, ldy, base + tb + 2 * k as u64, n, k, nn, pf_t16_fuse())
    }

    /// y[n][ldy] = x[n][ldx] (cols 0..k) . W[r0..r0+rows]^T in int8 (LUMA_PREFILL_I8): x per token and W
    /// per row on int8 levels, s8 x s8 -> s32 (cuBLAS), scaled in place. Only for q_b, o_b and the Engram projection,
    /// where that measured free (held-out KL unchanged); the shared expert, o_a and the small attention / indexer
    /// matrices cost +0.005-0.007 KL and stay f16. f16 (gemm_group) when a dimension is not a multiple of 4 or `which`
    /// (I8_QB / I8_OB / I8_ENG) is in LUMA_PREFILL_I8_SKIP.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm8(&self, pb: &PrefillBufs, which: u8, w: &DMat, r0: usize, rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        if !prefill_i8() || prefill_i8_skip() & which != 0 || n % 4 != 0 || k % 4 != 0 || rows % 4 != 0 || ldy % 4 != 0 || w.act_fp8 || rows > 32768 || n > pb.sub || w.m1.is_some() {
            // whole matrices through gemm (it applies act_fp8's activation rounding; gemm_group does not)
            return if r0 == 0 && rows == w.rows && k == w.cols && ldx == w.cols && ldy == w.rows {
                self.gemm(pb, w, x, y, n)
            } else {
                self.gemm_group(pb, w, r0, rows, k, x, ldx, y, ldy, n)
            };
        }
        let g = &self.g;
        let (act, wq) = (pb.act16.ptr, pb.w16.ptr);
        let (sw, sx) = (pb.i8d.ptr, pb.i8d.ptr + 32768 * 4);
        g.launch(self.k["quant_rows_i8"], (n as u32, 1, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(act), Arg::P(sx), Arg::I(k as i32)])?;
        match w.q6.as_ref() {
            Some((hi, sc, d)) => {
                let kk = w.cols;
                g.launch(self.k["dequant_q6p_i8_rows"], (rows as u32, 1, 1), 256, 0, &[Arg::P(w.buf.ptr + (r0 * kk / 2) as u64), Arg::P(hi.ptr + (r0 * kk / 4) as u64), Arg::P(sc.ptr + (r0 * kk / 16) as u64), Arg::P(d.ptr + (r0 * kk / 256 * 2) as u64), Arg::P(wq), Arg::P(sw), Arg::I(kk as i32)])?;
            }
            None => {
                let (wp, sp, id) = w.ptrs(r0);
                g.launch(self.k["dequant_i8_rows"], (rows as u32, 1, 1), 256, 0, &[Arg::I(id), Arg::P(wp), Arg::P(sp), Arg::P(wq), Arg::P(sw), Arg::I(rows as i32), Arg::I(k as i32)])?;
            }
        }
        g.gemm_i8(act, wq, y, n, k, rows, ldy)?;
        g.launch(self.k["scale_i32_rows"], ((rows as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(y), Arg::I(ldy as i32), Arg::I(rows as i32), Arg::P(sx), Arg::P(sw)])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_raw(&self, pb: &PrefillBufs, ty: i32, wp: u64, sp: u64, rows: usize, cols: usize, act_fp8: bool, x: u64, y: u64, n: usize) -> Result<()> {
        let g = &self.g;
        let nx = n * cols;
        let mut xin = x;
        if act_fp8 {
            g.launch(self.k["fake_fp8_copy"], ((nx as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(pb.tmp.ptr), Arg::I(nx as i32)])?;
            xin = pb.tmp.ptr;
        }
        g.launch(self.k["to_f16"], ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xin), Arg::P(pb.act16.ptr), Arg::I(nx as i32)])?;
        self.dequant16(ty, wp, sp, pb.w16.ptr, rows, cols)?;
        self.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.act16.ptr, pb.w16.ptr, y, n, cols, rows, rows)
    }

    pub(super) fn hc_mixes_rows(&self, fnw: &(DMat, Buf, Buf), h: u64, out: u64, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        // 12 tokens x 12 mixes per block (hc_dots_t12m12: fn read from L2 once per 12 tokens, identical dots);
        // LUMA_HC_DOTS_T=1: one token per block (hc_dots_t); LUMA_HC_OLD=1: one block per mix
        static OLD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LUMA_HC_OLD").is_some());
        static ONE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LUMA_HC_DOTS_T").is_some());
        let args = [Arg::P(fnw.0.buf.ptr), Arg::P(h), Arg::P(out), Arg::I((c.hc * c.dim) as i32), Arg::F(c.eps), Arg::I(n as i32)];
        if *OLD {
            self.g.launch(self.k["hc_dots"], (24, n as u32, 1), 256, 0, &args[..5])?;
        } else if *ONE {
            self.g.launch(self.k["hc_dots_t"], (1, n as u32, 1), 256, 0, &args[..5])?;
        } else {
            self.g.launch(self.hk("hc_dots_t12m12", "hc_dots_t12m12_hb"), (2, (n as u32).div_ceil(12), 1), 256, 0, &args)?;
        }
        self.g.launch(self.k["hc_finish_w"], ((n as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(out), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32), Arg::I(n as i32)])
    }

    pub(super) fn rms_rows(&self, x: u64, w: &Buf, out: u64, n: usize, rows: usize, round: bool) -> Result<()> {
        self.g.launch(self.k["rmsnorm"], (rows as u32, 1, 1), 1024, 0, &[Arg::P(x), Arg::P(w.ptr), Arg::P(out), Arg::I(n as i32), Arg::I(n as i32), Arg::I(n as i32), Arg::F(self.m.cfg.eps), Arg::I(round as i32)])
    }

    pub(super) fn rope_rows(&self, x: u64, heads: usize, hd: usize, compressed: bool, pos: u64, rows: usize, inverse: bool) -> Result<()> {
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        self.g.launch(self.k["rope_pos"], (rows as u32, 1, 1), 256, 0, &[Arg::P(x), Arg::P(f.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(self.m.cfg.rope_dim as i32), Arg::I((heads * hd) as i32), Arg::P(pos), Arg::I(inverse as i32)])
    }

    /// rows r0..r0 + rows of a dense matrix that is not EXL3, as f16 [rows][cols] at `out`
    pub(super) fn dequant_rows_f16(&self, w: &DMat, r0: usize, rows: usize, out: u64) -> Result<()> {
        if let Some((hi, sc, d)) = w.q6.as_ref() {
            let kk = w.cols;
            return self.g.launch(self.k["dequant_q6p_f16"], ((kk as u32).div_ceil(256), rows as u32, 1), 256, 0, &[Arg::P(w.buf.ptr + (r0 * kk / 2) as u64), Arg::P(hi.ptr + (r0 * kk / 4) as u64), Arg::P(sc.ptr + (r0 * kk / 16) as u64), Arg::P(d.ptr + (r0 * kk / 256 * 2) as u64), Arg::P(out), Arg::I(rows as i32), Arg::I(kk as i32)]);
        }
        let (wp, sp, id) = w.ptrs(r0);
        self.dequant16(id, wp, sp, out, rows, w.cols)
    }

    /// q6-plane weights: rows [r0, r0 + rows) dequantized to f16, x packed from stride ldx, y with stride ldy
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_q6(&self, pb: &PrefillBufs, w: &DMat, r0: usize, rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        self.g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
        self.dequant_rows_f16(w, r0, rows, pb.w16.ptr)?;
        self.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.act16.ptr, pb.w16.ptr, y, n, k, rows, ldy)
    }

    /// y[n][ldy] (cols y0..) = x[n][ldx] (cols x0..x0+k) . W[r0..r0+rows]^T  (strided operands for the grouped wo_a)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_group(&self, pb: &PrefillBufs, w: &DMat, r0: usize, rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        if let Some(m1) = &w.m1 {
            anyhow::ensure!(r0 % m1.n == 0 && rows == m1.n && k == m1.k, "EXL3 dense: rows {r0}+{rows} x {k} of a {} x {} batch", m1.k, m1.n);
            return self.gemm_m1(pb, w, m1, r0 / m1.n, x, ldx, y, ldy, n);
        }
        if w.q6.is_some() {
            return self.gemm_q6(pb, w, r0, rows, k, x, ldx, y, ldy, n);
        }
        // pack x columns into act16 [n][k]
        self.g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
        self.dequant_rows_f16(w, r0, rows, pb.w16.ptr)?;
        self.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.act16.ptr, pb.w16.ptr, y, n, k, rows, ldy)
    }

    /// Pre-dequantize all dense matrices needed for layer `li`'s attention passes into pb.w16 (returns None if
    /// disabled, single-pass, i8-prefill active on non-EXL3 q_b/o_b, or total exceeds pb.w16).
    pub(super) fn build_attn_w16(&self, pb: &PrefillBufs, l: &LayerW, li: usize, kv_end: usize, tn: usize) -> Result<Option<AttnW16>> {
        if !pf_once_dq() {
            return Ok(None);
        }
        let c = &self.m.cfg;
        let need_full = kv_end < tn;
        if need_full {
            let i8_on = prefill_i8();
            if i8_on && ((prefill_i8_skip() & I8_QB == 0 && l.q_b.m1.is_none()) || (prefill_i8_skip() & I8_OB == 0 && l.o_b.m1.is_none())) {
                return Ok(None);
            }
            if l.o_a.m1.is_none() {
                return Ok(None);
            }
        }
        let ratio = self.m.layers[li].ratio;
        let compressed = ratio > 0;
        let is_src = compressed && c.kv_sources.contains(&li);
        let is_idx = compressed && c.index_sources.contains(&li);
        let mut off = 0usize;
        let mut alloc = |bytes: usize| -> Option<u64> {
            let b = bytes.div_ceil(256) * 256;
            if off + b > pb.w16.bytes {
                return None;
            }
            let p = pb.w16.ptr + off as u64;
            off += b;
            Some(p)
        };
        let dmat_bytes = |w: &DMat| if let Some(m1) = &w.m1 { m1.k * m1.n * 2 } else { w.rows * w.cols * 2 };
        let Some(kv) = alloc(dmat_bytes(l.kv)) else { return Ok(None) };
        let (mut q_a, mut q_b, mut o_b) = (0u64, 0u64, 0u64);
        let mut o_a = vec![];
        if need_full {
            let (Some(p_qa), Some(p_qb), Some(p_ob)) = (alloc(dmat_bytes(l.q_a)), alloc(dmat_bytes(l.q_b)), alloc(dmat_bytes(l.o_b))) else {
                return Ok(None);
            };
            (q_a, q_b, o_b) = (p_qa, p_qb, p_ob);
            let m1 = l.o_a.m1.as_ref().unwrap();
            for _ in 0..c.o_groups {
                let Some(p) = alloc(m1.k * m1.n * 2) else { return Ok(None) };
                o_a.push(p);
            }
        }
        let (mut comp_kv, mut comp_gate, mut idx_k, mut idx_q_b, mut idx_proj) = (0u64, 0u64, 0u64, 0u64, 0u64);
        if is_src {
            let Some(p) = alloc(dmat_bytes(l.s.comp_kv.as_ref().unwrap())) else { return Ok(None) };
            comp_kv = p;
            if ratio > 1 {
                let Some(p) = alloc(dmat_bytes(l.s.comp_gate.as_ref().unwrap())) else { return Ok(None) };
                comp_gate = p;
            }
            if is_idx {
                let Some(p) = alloc(dmat_bytes(l.s.idx_k.as_ref().unwrap())) else { return Ok(None) };
                idx_k = p;
            }
        }
        if is_idx && need_full {
            let (Some(p_iq), Some(p_ip)) = (alloc(dmat_bytes(l.s.idx_q_b.as_ref().unwrap())), alloc(dmat_bytes(l.s.idx_proj.as_ref().unwrap()))) else {
                return Ok(None);
            };
            (idx_q_b, idx_proj) = (p_iq, p_ip);
        }
        // All matrices fit in pb.w16 — dequantize each once!
        self.dequant_dmat_f16(l.kv, 0, kv)?;
        if need_full {
            self.dequant_dmat_f16(l.q_a, 0, q_a)?;
            self.dequant_dmat(l.q_b, 0, q_b, I8_QOB | I8_M1_QB)?;
            self.dequant_dmat(l.o_b, 0, o_b, I8_QOB | I8_M1_OB)?;
            for (gi, &p) in o_a.iter().enumerate() {
                self.dequant_dmat(l.o_a, gi, p, I8_OSH)?;
            }
        }
        if comp_kv != 0 {
            self.dequant_dmat_f16(l.s.comp_kv.as_ref().unwrap(), 0, comp_kv)?;
        }
        if comp_gate != 0 {
            self.dequant_dmat_f16(l.s.comp_gate.as_ref().unwrap(), 0, comp_gate)?;
        }
        if idx_k != 0 {
            self.dequant_dmat_f16(l.s.idx_k.as_ref().unwrap(), 0, idx_k)?;
        }
        if idx_q_b != 0 {
            self.dequant_dmat_f16(l.s.idx_q_b.as_ref().unwrap(), 0, idx_q_b)?;
        }
        if idx_proj != 0 {
            self.dequant_dmat_f16(l.s.idx_proj.as_ref().unwrap(), 0, idx_proj)?;
        }
        Ok(Some(AttnW16 { q_a, q_b, kv, o_a, o_b, comp_kv, comp_gate, idx_k, idx_q_b, idx_proj }))
    }

    /// Whether `queries` leaves q as bf16 for `attend` (LUMA_PF_Q_BF16): when the fast attention kernel will read it
    pub(super) fn q_bf16(&self, pb: &PrefillBufs, l: &LayerW, n: usize) -> bool {
        let c = &self.m.cfg;
        let (hd, nh) = (c.head_dim, c.n_heads);
        n > 8
            && pf_q_bf16()
            && pf_t16_fuse()
            && pb.attn_tc.fast
            && ds_pf_fp16_acc() >= 2
            && l.q_b.m1.as_ref().is_some_and(|m1| {
                m1.batch == 1
                    && m1.k == l.q_b.cols
                    && m1.k % 128 == 0
                    && m1.n == l.q_b.rows
                    && m1.n == nh * hd
                    && m1.n % 128 == 0
                    && hd % 4 == 0
                    && c.rope_dim % 4 == 0
                    && c.rope_dim <= hd
                    && (hd - c.rope_dim) % 4 == 0
                    && n * m1.n * 2 <= pb.tmp.bytes
            })
    }

    /// q of `n` rows of the attention's input `x` at the positions `pos`, RoPE applied, into pb.q; the low-rank rows it comes
    /// from stay in pb.qr for the indexer
    #[allow(clippy::too_many_arguments)]
    pub(super) fn queries(&self, pb: &PrefillBufs, l: &LayerW, x: u64, pos: u64, n: usize, compressed: bool, q_bf16: bool, aw: Option<&AttnW16>) -> Result<()> {
        let c = &self.m.cfg;
        let (hd, nh) = (c.head_dim, c.n_heads);
        if let Some(wc) = aw {
            self.gemm_w16(pb, l.q_a, 0, wc.q_a, x, l.q_a.cols, pb.qr.ptr, l.q_a.rows, n)?;
        } else {
            self.gemm(pb, l.q_a, x, pb.qr.ptr, n)?;
        }
        self.rms_rows(pb.qr.ptr, &l.s.q_a_norm, pb.qr.ptr, c.q_lora, n, true)?;
        if dense_i8(l.q_b, I8_QOB | I8_M1_QB) {
            let (y, ldy) = (pb.q.ptr, l.q_b.rows);
            let out = if q_bf16 { DenseOut::Q { y, ldy, pos, compressed } } else { DenseOut::F32 { y, ldy } };
            self.gemm_m1_i8(pb, l.q_b, 0, aw.map(|a| a.q_b), "pack_t16_pre_i8", pb.qr.ptr, l.q_b.cols, out, n)?;
            if !q_bf16 {
                self.rope_rows(y, nh, hd, compressed, pos, n, false)?;
            }
        } else if q_bf16 {
            let m1 = l.q_b.m1.as_ref().unwrap();
            if let Some(wc) = aw {
                self.gemm_w16_q_bf16(pb, l.q_b, m1, wc.q_b, pb.qr.ptr, l.q_b.cols, pb.q.ptr, l.q_b.rows, n, pos, compressed)?;
            } else {
                self.gemm_m1_q_bf16(pb, l.q_b, m1, pb.qr.ptr, l.q_b.cols, pb.q.ptr, l.q_b.rows, n, pos, compressed)?;
            }
        } else {
            if let Some(wc) = aw {
                self.gemm_w16(pb, l.q_b, 0, wc.q_b, pb.qr.ptr, l.q_b.cols, pb.q.ptr, l.q_b.rows, n)?;
            } else {
                self.gemm8(pb, I8_QB, l.q_b, 0, l.q_b.rows, l.q_b.cols, pb.qr.ptr, l.q_b.cols, pb.q.ptr, l.q_b.rows, n)?;
            }
            self.rope_rows(pb.q.ptr, nh, hd, compressed, pos, n, false)?;
        }
        Ok(())
    }

    /// The window KV of chunk rows r0..r0 + n (attention input `x`) into their rows of pb.wins, past the ring's
    pub(super) fn window_kv(&self, pb: &PrefillBufs, l: &LayerW, x: u64, r0: usize, n: usize, compressed: bool, aw: Option<&AttnW16>) -> Result<()> {
        let hd = self.m.cfg.head_dim;
        if let Some(wc) = aw {
            self.gemm_w16(pb, l.kv, 0, wc.kv, x, l.kv.cols, pb.kv.ptr, l.kv.rows, n)?;
        } else {
            self.gemm(pb, l.kv, x, pb.kv.ptr, n)?;
        }
        self.rms_rows(pb.kv.ptr, &l.s.kv_norm, pb.kv.ptr, hd, n, false)?;
        self.rope_rows(pb.kv.ptr, 1, hd, compressed, pb.pos.ptr + (r0 * 4) as u64, n, false)?;
        self.fake_fp8(pb.kv.ptr, n * hd)?;
        let nv = n * hd;
        self.g.launch(self.k["store_bf16"], ((nv as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.kv.ptr), Arg::P(self.win_row(pb, r0)), Arg::I(nv as i32)])
    }

    /// chunk row `r` in pb.wins
    pub(super) fn win_row(&self, pb: &PrefillBufs, r: usize) -> u64 {
        let c = &self.m.cfg;
        pb.wins.ptr + ((c.window + r) * c.head_dim * 2) as u64
    }

    /// The newest of `n` window rows at `src`, positions p.., into their slots of `ring`
    pub(super) fn to_ring(&self, src: u64, ring: u64, p: usize, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        self.g.launch(self.k["ring_scatter"], (n as u32, 1, 1), 128, 0, &[Arg::P(src), Arg::P(ring), Arg::I(p as i32), Arg::I(n as i32), Arg::I(c.window as i32), Arg::I(c.head_dim as i32)])
    }

    /// The compressed latents of `n` rows of the attention's input `x` from position `p` on, before their RoPE, into pb.lat;
    /// `state`: a pair compressor's carried half
    #[allow(clippy::too_many_arguments)]
    pub(super) fn latents(&self, pb: &PrefillBufs, l: &LayerW, ratio: usize, state: (u64, u64), x: u64, p: usize, n: usize, aw: Option<&AttnW16>) -> Result<Latents> {
        let hd = self.m.cfg.head_dim;
        let (ck, norm) = (l.s.comp_kv.as_ref().unwrap(), l.s.comp_norm.as_ref().unwrap());
        if ratio == 1 {
            if let Some(wc) = aw {
                self.gemm_w16(pb, ck, 0, wc.comp_kv, x, ck.cols, pb.lat.ptr, ck.rows, n)?;
            } else {
                self.gemm(pb, ck, x, pb.lat.ptr, n)?;
            }
            self.rms_rows(pb.lat.ptr, norm, pb.lat.ptr, hd, n, false)?;
            let pos = if pf_idx_clean() { vec![] } else { (0..n).map(|t| (p + t) as i32).collect() };
            return Ok(Latents { n, lin: (p as i32, 1), pos });
        }
        let cg = l.s.comp_gate.as_ref().unwrap();
        if let Some(wc) = aw {
            self.gemm_w16(pb, ck, 0, wc.comp_kv, x, ck.cols, pb.ckv.ptr, ck.rows, n)?;
            self.gemm_w16(pb, cg, 0, wc.comp_gate, x, cg.cols, pb.csc.ptr, cg.rows, n)?;
        } else {
            self.gemm(pb, ck, x, pb.ckv.ptr, n)?;
            self.gemm(pb, cg, x, pb.csc.ptr, n)?;
        }
        let (ks, ss) = state;
        let off = p % 2; // 1: the first group's first token is in the carried state
        let total = off + n;
        let groups = total / 2;
        if groups > 0 {
            self.g.launch(self.k["compress_pairs"], (groups as u32, 1, 1), 512, 0, &[Arg::P(pb.ckv.ptr), Arg::P(pb.csc.ptr), Arg::P(ks), Arg::P(ss), Arg::I(off as i32), Arg::P(pb.lat.ptr), Arg::I(hd as i32)])?;
            self.rms_rows(pb.lat.ptr, norm, pb.lat.ptr, hd, groups, false)?;
        }
        // a trailing half group waits in the state (slot 0 = position with p % 2 == 0)
        if total % 2 == 1 {
            let last = n - 1;
            self.g.dtod(ks, pb.ckv.ptr + (last * hd * 4) as u64, hd * 4)?;
            self.g.dtod(ss, pb.csc.ptr + (last * hd * 4) as u64, hd * 4)?;
        }
        // group g ends at row 2g + 1 - off: position p_end; the latent sits at p_end + 1 - ratio
        let pos = if pf_idx_clean() { vec![] } else { (0..groups).map(|gi| (p + 2 * gi + 1 - off + 1 - 2) as i32).collect() };
        Ok(Latents { n: groups, lin: ((p - off) as i32, 2), pos })
    }

    /// The index keys of the latents in pb.lat (before `comp_store`), as codes and units at `codes` / `units`
    pub(super) fn index_keys(&self, pb: &PrefillBufs, l: &LayerW, lat: &Latents, codes: u64, units: u64, aw: Option<&AttnW16>) -> Result<()> {
        let id = self.m.cfg.idx_dim;
        // keys from the pre-RoPE latents
        let ik = l.s.idx_k.as_ref().unwrap();
        if let Some(wc) = aw {
            self.gemm_w16(pb, ik, 0, wc.idx_k, pb.lat.ptr, ik.cols, pb.ckv.ptr, ik.rows, lat.n)?;
        } else {
            self.gemm(pb, ik, pb.lat.ptr, pb.ckv.ptr, lat.n)?;
        }
        self.rms_rows(pb.ckv.ptr, l.s.idx_k_norm.as_ref().unwrap(), pb.ckv.ptr, id, lat.n, false)?;
        self.fill_lat_pos(pb, lat)?;
        self.rope_rows(pb.ckv.ptr, 1, id, true, pb.ns.ptr, lat.n, false)?;
        self.fake_fp4(pb.ckv.ptr, lat.n * id, 32, false)?;
        self.mxfp4_codes(pb.ckv.ptr, lat.n * id / 32, codes, units)
    }

    /// `nb` blocks of 32 MXFP4-rounded values as codes and units
    fn mxfp4_codes(&self, x: u64, nb: usize, codes: u64, units: u64) -> Result<()> {
        self.g.launch(self.k["mxfp4_codes_f32"], ((nb as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(codes), Arg::P(units), Arg::I(nb as i32)])
    }

    /// The latents in pb.lat, RoPE applied (in place), as packed FP4 rows at `dst`
    pub(super) fn comp_store(&self, pb: &PrefillBufs, lat: &Latents, dst: u64) -> Result<()> {
        let hd = self.m.cfg.head_dim;
        self.fill_lat_pos(pb, lat)?;
        self.rope_rows(pb.lat.ptr, 1, hd, true, pb.ns.ptr, lat.n, false)?;
        self.g.launch(self.k["store_fp4_e4m3"], (((lat.n * hd / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(pb.lat.ptr), Arg::P(dst), Arg::I((lat.n * hd) as i32), Arg::I(hd as i32)])
    }

    /// Write the latents' RoPE positions into `pb.ns`: GPU `fill_linear_i32` when `LUMA_PF_IDX_CLEAN` is on,
    /// else `htod_sync`.
    fn fill_lat_pos(&self, pb: &PrefillBufs, lat: &Latents) -> Result<()> {
        if pf_idx_clean() {
            self.g.launch(self.k["fill_linear_i32"], ((lat.n as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.ns.ptr), Arg::I(lat.lin.0), Arg::I(lat.lin.1), Arg::I(lat.n as i32)])
        } else {
            self.g.htod_sync(pb.ns.ptr, &lat.pos)
        }
    }

    /// Layer `li`'s picks of compressed rows for the queries `q` (their low-rank rows are in pb.qr), into pb.compidx
    pub(super) fn indexer(&self, pb: &PrefillBufs, l: &LayerW, li: usize, q: Queries, aw: Option<&AttnW16>) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let Queries { x, r0, n, tn, p0, keys } = q;
        let ratio = m.layers[li].ratio;
        let (id, nhh) = (c.idx_dim, c.idx_heads);
        let iqb = l.s.idx_q_b.as_ref().unwrap();
        if let Some(wc) = aw {
            self.gemm_w16(pb, iqb, 0, wc.idx_q_b, pb.qr.ptr, iqb.cols, pb.iq.ptr, iqb.rows, n)?;
        } else {
            self.gemm(pb, iqb, pb.qr.ptr, pb.iq.ptr, n)?;
        }
        self.rope_rows(pb.iq.ptr, nhh, id, true, pb.pos.ptr + (r0 * 4) as u64, n, false)?;
        self.fake_fp4(pb.iq.ptr, n * nhh * id, 32, false)?;
        self.mxfp4_codes(pb.iq.ptr, n * nhh * id / 32, pb.iq_codes.0.ptr, pb.iq_codes.1.ptr)?;
        // LUMA_PF_IDX_FP4: before the candidate layer (every key scored for every query: nearly all of the indexer's time) the
        // queries packed as FP4 over their f32 values, 64 bytes a head, then a word of scales a head
        let fp4 = self.idx_fp4.filter(|_| li < c.cand_layer);
        let (q4, qs) = (pb.iq.ptr, pb.iq.ptr + (n * nhh * id / 2) as u64);
        if let Some((pack, _)) = fp4 {
            let q = n * nhh;
            self.g.launch(pack, ((q as u32).div_ceil(16), 1, 1), 256, 0, &[Arg::P(pb.iq_codes.0.ptr), Arg::P(pb.iq_codes.1.ptr), Arg::P(q4), Arg::P(qs), Arg::I(q as i32)])?;
        }
        let ip = l.s.idx_proj.as_ref().unwrap();
        if let Some(wc) = aw {
            self.gemm_w16(pb, ip, 0, wc.idx_proj, x, ip.cols, pb.iw.ptr, ip.rows, n)?;
        } else {
            self.gemm(pb, ip, x, pb.iw.ptr, n)?;
        }
        let wscale = (id as f32).powf(-0.5) * (nhh as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (((n * nhh) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.iw.ptr), Arg::I((n * nhh) as i32), Arg::F(wscale)])?;
        let nbmax = pb.nbmax;
        let cone = (c.n_layers - 1 - c.cand_layer) * c.window; // decoder queries whose candidate masks layer 20 keeps
        let keep0 = tn.saturating_sub(cone); // chunk row of keep_tail row 0 (tn = chunk length; this pass may end earlier)
        let tail_start = if li == c.cand_layer { keep0 } else { usize::MAX };
        let clean = pf_idx_clean();
        for s0 in (0..n).step_by(pb.qrows) {
            let rows = pb.qrows.min(n - s0);
            let base = p0 + r0 + s0 + 1;
            let n_max = (base + rows - 1) / ratio;
            if n_max == 0 {
                // nothing visible yet: no compressed rows for these queries
                let dst = pb.compidx.ptr + ((r0 + s0) * c.idx_topk * 4) as u64;
                if clean {
                    self.g.memset_u32(dst, u32::MAX, rows * c.idx_topk)?;
                } else {
                    let neg = vec![-1i32; rows * c.idx_topk];
                    self.g.htod_sync(dst, &neg)?;
                }
                continue;
            }
            if clean {
                self.g.launch(self.k["fill_div_i32"], ((rows as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.ns.ptr), Arg::I(base as i32), Arg::I(ratio as i32), Arg::I(rows as i32)])?;
            } else {
                let ns: Vec<i32> = (0..rows).map(|t| ((base + t) / ratio) as i32).collect();
                self.g.htod_sync(pb.ns.ptr, &ns)?;
            }
            let (qc, qu) = (pb.iq_codes.0.ptr + (s0 * nhh * id) as u64, pb.iq_codes.1.ptr + (s0 * nhh * id / 32 * 4) as u64);
            let iw = pb.iw.ptr + (s0 * nhh * 4) as u64;
            let rr = crate::topk::Rows { scores: pb.score.ptr, lds: n_max, rows, ns: pb.ns.ptr, n_max };
            let out = pb.compidx.ptr + ((r0 + s0) * c.idx_topk * 4) as u64;
            if li == c.cand_layer {
                let nb_cur = n_max.div_ceil(c.cand_block);
                let fused_bmax = clean && c.cand_block == 8 && pb.topk_scratch.bytes >= crate::topk::TopK::blocks_from_bmax_scratch(n_max, c.cand_block, c.cand_blocks, rows);
                if fused_bmax {
                    self.idx_score_i8_bmax(qc, qu, keys, iw, pb.score.ptr, pb.topk_scratch.ptr, pb.ns.ptr, n_max, rows, nb_cur)?;
                    self.topk.blocks_from_bmax(self.g, &rr, c.cand_block, c.cand_blocks, pb.keep.ptr, nbmax, pb.topk_scratch.ptr)?;
                } else {
                    self.idx_score_i8(qc, qu, keys, iw, pb.score.ptr, pb.ns.ptr, n_max, rows)?;
                    self.topk.blocks(self.g, &rr, c.cand_block, c.cand_blocks, pb.keep.ptr, nbmax, pb.topk_scratch.ptr)?;
                }
                self.topk.topk(self.g, &rr, c.idx_topk, 0, nbmax, c.cand_block, out, c.idx_topk, pb.topk_scratch.ptr)?;
                // keep the candidate masks of the decoder tail's queries for layers 24..36
                if clean {
                    let t0 = tail_start.saturating_sub(r0 + s0);
                    if t0 < rows {
                        self.g.dtod(pb.keep_tail.ptr + ((r0 + s0 + t0 - tail_start) * nbmax) as u64, pb.keep.ptr + (t0 * nbmax) as u64, (rows - t0) * nbmax)?;
                    }
                } else {
                    for t in 0..rows {
                        let q = r0 + s0 + t; // chunk row
                        if q >= tail_start {
                            self.g.dtod(pb.keep_tail.ptr + ((q - tail_start) * nbmax) as u64, pb.keep.ptr + (t * nbmax) as u64, nbmax)?;
                        }
                    }
                }
            } else if li > c.cand_layer {
                // decoder index layers: queries are the tail rows, masks saved by layer 20
                let mask = pb.keep_tail.ptr + ((r0 + s0 - keep0) * nbmax) as u64;
                if clean && c.cand_block == 8 && ratio == m.layers[c.cand_layer].ratio {
                    self.idx_score_i8_mask(qc, qu, keys, iw, pb.score.ptr, pb.ns.ptr, n_max, rows, mask, nbmax)?;
                } else {
                    self.idx_score_i8(qc, qu, keys, iw, pb.score.ptr, pb.ns.ptr, n_max, rows)?;
                }
                self.topk.topk(self.g, &rr, c.idx_topk, mask, nbmax, c.cand_block, out, c.idx_topk, pb.topk_scratch.ptr)?;
            } else {
                if let Some((_, score)) = fp4 {
                    const QN: usize = 16; // queries a block scores over the keys it staged
                    let (q4, qs) = (q4 + (s0 * nhh * id / 2) as u64, qs + (s0 * nhh * 4) as u64);
                    self.g.launch(
                        score,
                        ((n_max as u32).div_ceil(64), rows.div_ceil(QN) as u32, 1),
                        256,
                        0,
                        &[Arg::P(q4), Arg::P(qs), Arg::P(keys.0), Arg::P(keys.1), Arg::P(iw), Arg::P(pb.score.ptr), Arg::P(pb.ns.ptr), Arg::I(n_max as i32), Arg::I(rows as i32), Arg::I(QN as i32)],
                    )?;
                } else {
                    self.idx_score_i8(qc, qu, keys, iw, pb.score.ptr, pb.ns.ptr, n_max, rows)?;
                }
                self.topk.topk(self.g, &rr, c.idx_topk, 0, nbmax, c.cand_block, out, c.idx_topk, pb.topk_scratch.ptr)?;
            }
        }
        Ok(())
    }


    /// indexer_score on int8 tensor cores: `rows` query rows (codes / units) against the first `n` index keys.
    /// LUMA_IDX_QP (default 8) query pairs per block share its staged keys (idx_qp)
    #[allow(clippy::too_many_arguments)]
    fn idx_score_i8(&self, qc: u64, qu: u64, keys: (u64, u64), w: u64, score: u64, nvis: u64, n: usize, rows: usize) -> Result<()> {
        static IDX_OPT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_IDX_OPT").is_ok_and(|v| v == "0"));
        if rows == 1 && *IDX_OPT {
            return self.g.launch(self.k["indexer_score_i8_1"], ((n as u32).div_ceil(64), 1, 1), 128, 0, &[Arg::P(qc), Arg::P(qu), Arg::P(keys.0), Arg::P(keys.1), Arg::P(w), Arg::P(score), Arg::P(nvis), Arg::I(n as i32), Arg::P(0), Arg::P(0)]);
        }
        let qp = idx_qp().min(rows.div_ceil(2)).max(1);
        self.g.launch(self.k["indexer_score_i8"], ((n as u32).div_ceil(64), (rows.div_ceil(2 * qp)) as u32, 1), 128, 0, &[Arg::P(qc), Arg::P(qu), Arg::P(keys.0), Arg::P(keys.1), Arg::P(w), Arg::P(score), Arg::P(nvis), Arg::I(n as i32), Arg::I(rows as i32), Arg::P(0), Arg::P(0), Arg::I(qp as i32)])
    }

    /// [DS-P22] LUMA_PF_IDX_CLEAN: dense prefill indexer_score_i8 fused with cand_block=8 topk_blockmax on cand_layer.
    #[allow(clippy::too_many_arguments)]
    fn idx_score_i8_bmax(&self, qc: u64, qu: u64, keys: (u64, u64), w: u64, score: u64, bmax: u64, nvis: u64, n: usize, rows: usize, nb_max: usize) -> Result<()> {
        let qp = idx_qp().min(rows.div_ceil(2)).max(1);
        self.g.launch(
            self.k["indexer_score_i8_bmax"],
            ((n as u32).div_ceil(64), (rows.div_ceil(2 * qp)) as u32, 1),
            128,
            0,
            &[Arg::P(qc), Arg::P(qu), Arg::P(keys.0), Arg::P(keys.1), Arg::P(w), Arg::P(score), Arg::P(bmax), Arg::P(nvis), Arg::I(n as i32), Arg::I(rows as i32), Arg::I(nb_max as i32), Arg::I(qp as i32)],
        )
    }

    /// [DS-P22] LUMA_PF_IDX_CLEAN: dense prefill indexer_score_i8 with cand_block=8 keep_mask block skipping for decoder index layers.
    #[allow(clippy::too_many_arguments)]
    fn idx_score_i8_mask(&self, qc: u64, qu: u64, keys: (u64, u64), w: u64, score: u64, nvis: u64, n: usize, rows: usize, keep_mask: u64, nbmax: usize) -> Result<()> {
        let qp = idx_qp().min(rows.div_ceil(2)).max(1);
        self.g.launch(
            self.k["indexer_score_i8_mask"],
            ((n as u32).div_ceil(64), (rows.div_ceil(2 * qp)) as u32, 1),
            128,
            0,
            &[Arg::P(qc), Arg::P(qu), Arg::P(keys.0), Arg::P(keys.1), Arg::P(w), Arg::P(score), Arg::P(nvis), Arg::I(n as i32), Arg::I(rows as i32), Arg::P(keep_mask), Arg::I(nbmax as i32), Arg::I(qp as i32)],
        )
    }

    /// The sparse attention of chunk rows `a.r0`.. on pb.q (`queries`), into pb.o
    pub(super) fn attend(&self, pb: &PrefillBufs, l: &LayerW, a: Attend) -> Result<()> {
        let c = &self.m.cfg;
        let (hd, nh, w, k) = (c.head_dim, c.n_heads, c.window, if a.comp != 0 { c.idx_topk } else { 0 });
        let row = |base: u64, width: usize| base + (a.r0 * width * 4) as u64;
        let (widx, cidx, sinks) = (row(pb.winidx.ptr, w), row(pb.compidx.ptr, c.idx_topk), l.s.sinks.ptr);
        // many queries: tensor-core kernel (5x the CUDA-core one at 4K tokens, same results to a bf16 step)
        if a.q_bf16 {
            pb.attn_tc.launch_bf16q(self.g, pb.q.ptr, pb.wins.ptr, widx, w, a.comp, cidx, k, sinks, pb.o.ptr, a.n, nh, hd)
        } else {
            pb.attn_tc.launch(self.g, pb.q.ptr, pb.wins.ptr, widx, w, a.comp, cidx, k, sinks, pb.o.ptr, a.n, nh, hd)
        }
    }

    /// The output projections of pb.o (`attend`'s rows) into their rows of pb.a
    pub(super) fn project(&self, pb: &PrefillBufs, l: &LayerW, a: Attend, aw: Option<&AttnW16>) -> Result<()> {
        let c = &self.m.cfg;
        let (d, hd, nh, r0, n) = (c.dim, c.head_dim, c.n_heads, a.r0, a.n);
        let y = pb.a.ptr + (r0 * d * 4) as u64;
        let gsz = nh * hd / c.o_groups;
        let fuse_oa_fp8 = pf_attn_fuse() && pf_t16_fuse() && l.o_a.m1.as_ref().is_some_and(|m1| m1.k == gsz && gsz % 128 == 0);
        self.rope_rows(pb.o.ptr, nh, hd, a.compressed, pb.pos.ptr + (r0 * 4) as u64, n, true)?;
        if !fuse_oa_fp8 {
            self.fake_fp8(pb.o.ptr, n * nh * hd)?;
        }
        // grouped output projection: group gi takes o[:, gi*gsz..] -> r[:, gi*olora..]; done as per-group GEMMs
        for gi in 0..c.o_groups {
            let (xin, yout) = (pb.o.ptr + (gi * gsz * 4) as u64, pb.r.ptr + (gi * c.o_lora * 4) as u64);
            if dense_i8(l.o_a, I8_OSH) {
                let pack = if fuse_oa_fp8 { "pack_t16_pre_fp8_i8" } else { "pack_t16_pre_i8" };
                self.gemm_m1_i8(pb, l.o_a, gi, aw.map(|a| a.o_a[gi]), pack, xin, nh * hd, DenseOut::F32 { y: yout, ldy: c.o_groups * c.o_lora }, n)?;
            } else if fuse_oa_fp8 {
                let m1 = l.o_a.m1.as_ref().unwrap();
                if let Some(wc) = aw {
                    self.gemm_w16_m1_pack(pb, l.o_a, m1, gi, wc.o_a[gi], xin, nh * hd, yout, c.o_groups * c.o_lora, n, "pack_t16_pre_fp8")?;
                } else {
                    self.gemm_m1_pack(pb, l.o_a, m1, gi, xin, nh * hd, yout, c.o_groups * c.o_lora, n, "pack_t16_pre_fp8")?;
                }
            } else if let Some(wc) = aw {
                self.gemm_w16(pb, l.o_a, gi, wc.o_a[gi], xin, nh * hd, yout, c.o_groups * c.o_lora, n)?;
            } else {
                // gather the group's columns: o is [n][nh*hd]; GEMM with ld = nh*hd needs a strided input -> copy via to_f16 per row block
                self.gemm_group(pb, l.o_a, gi * c.o_lora, c.o_lora, gsz, xin, nh * hd, yout, c.o_groups * c.o_lora, n)?;
            }
        }
        let fuse_ob_bf16 = pf_attn_fuse() && pf_t16_fuse() && l.o_b.m1.as_ref().is_some_and(|m1| m1.k % 128 == 0);
        if dense_i8(l.o_b, I8_QOB | I8_M1_OB) {
            self.gemm_m1_i8(pb, l.o_b, 0, aw.map(|a| a.o_b), "pack_t16_pre_bf16_i8", pb.r.ptr, l.o_b.cols, DenseOut::F32 { y, ldy: l.o_b.rows }, n)
        } else if fuse_ob_bf16 {
            let m1 = l.o_b.m1.as_ref().unwrap();
            if let Some(wc) = aw {
                self.gemm_w16_m1_pack(pb, l.o_b, m1, 0, wc.o_b, pb.r.ptr, l.o_b.cols, y, l.o_b.rows, n, "pack_t16_pre_bf16")
            } else {
                self.gemm_m1_pack(pb, l.o_b, m1, 0, pb.r.ptr, l.o_b.cols, y, l.o_b.rows, n, "pack_t16_pre_bf16")
            }
        } else {
            let nr = n * c.o_groups * c.o_lora;
            self.g.launch(self.k["round_bf16"], ((nr as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.r.ptr), Arg::I(nr as i32)])?;
            if let Some(wc) = aw {
                self.gemm_w16(pb, l.o_b, 0, wc.o_b, pb.r.ptr, l.o_b.cols, y, l.o_b.rows, n)
            } else {
                self.gemm8(pb, I8_OB, l.o_b, 0, l.o_b.rows, l.o_b.cols, pb.r.ptr, l.o_b.cols, y, l.o_b.rows, n)
            }
        }
    }

    /// Bytes of one of the shared expert's three matrices as f16, side by side in pb.w16 (`shared_w16`)
    fn shared_msz(&self) -> usize {
        (self.m.cfg.inter * self.m.cfg.dim * 2).div_ceil(256) * 256
    }

    /// Whether `shared_w16`'s matrices fit pb.w16
    pub(super) fn shared_fits(&self, pb: &PrefillBufs) -> bool {
        3 * self.shared_msz() <= pb.w16.bytes
    }

    /// The shared expert's matrices dequantized once into pb.w16, for `shared` with `cached`
    pub(super) fn shared_w16(&self, pb: &PrefillBufs, l: &LayerW) -> Result<()> {
        let bit = if dense_i8(l.gate, I8_OSH) && dense_i8(l.up, I8_OSH) && dense_i8(l.down, I8_OSH) { I8_OSH } else { 0 };
        for (i, w) in [l.gate, l.up, l.down].into_iter().enumerate() {
            self.dequant_dmat(w, 0, pb.w16.ptr + (i * self.shared_msz()) as u64, bit)?;
        }
        Ok(())
    }

    /// The shared expert on `n` rows of the FFN input at `x` (bf16 where the buffers are narrow), into `y`
    pub(super) fn shared(&self, pb: &PrefillBufs, l: &LayerW, x: u64, y: u64, n: usize, cached: bool) -> Result<()> {
        let c = &self.m.cfg;
        let (d, inter, msz, mut xs) = (c.dim, c.inter, self.shared_msz(), x);
        if let Some(xp) = pb.xp.as_ref() {
            let nv = n * d;
            self.g.launch(self.k["qwp_bf16_f32"], ((nv as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xs), Arg::P(xp.ptr), Arg::P(nv as u64)])?;
            xs = xp.ptr;
        }
        if dense_i8(l.gate, I8_OSH) && dense_i8(l.up, I8_OSH) && dense_i8(l.down, I8_OSH) {
            let w = |i: usize| cached.then_some(pb.w16.ptr + (i * msz) as u64);
            self.gemm_m1_i8(pb, l.gate, 0, w(0), "pack_t16_pre_i8", xs, d, DenseOut::F32 { y: pb.gg.ptr, ldy: inter }, n)?;
            self.gemm_m1_i8(pb, l.up, 0, w(1), "pack_t16_pre_i8", xs, d, DenseOut::F32 { y: pb.gu.ptr, ldy: inter }, n)?;
            self.g.launch(self.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(0), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
            return self.gemm_m1_i8(pb, l.down, 0, w(2), "pack_h_t16_pre_i8", pb.h16.ptr, inter, DenseOut::F32 { y, ldy: d }, n);
        }
        if cached {
            let (wg, wu, wd) = (pb.w16.ptr, pb.w16.ptr + msz as u64, pb.w16.ptr + (2 * msz) as u64);
            self.gemm_w16(pb, l.gate, 0, wg, xs, d, pb.gg.ptr, inter, n)?;
            self.gemm_w16(pb, l.up, 0, wu, xs, d, pb.gu.ptr, inter, n)?;
            self.g.launch(self.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(0), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
            if let Some(m1) = &l.down.m1 {
                let (k, nn) = (m1.k, m1.n);
                let base = l.down.buf.ptr;
                let tb = crate::t16::trellis_bytes(m1.k2, k, nn) as u64;
                let wgrid = |cols: usize| (((cols / 128 * n) as u32).div_ceil(4), 1, 1);
                self.g.launch(self.k["t16_pre"], wgrid(k), 128, 0, &[Arg::P(pb.h16.ptr), Arg::P(pb.h16.ptr), Arg::P(base + tb), Arg::I(k as i32), Arg::I(n as i32)])?;
                self.gemm_pf_t16_post(pb, ds_pf_fp16_acc() >= 2, pb.h16.ptr, wd, y, d, base + tb + 2 * k as u64, n, k, nn, pf_t16_fuse())?;
            } else {
                self.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.h16.ptr, wd, y, n, inter, d, d)?;
            }
            return Ok(());
        }
        self.gemm(pb, l.gate, xs, pb.gg.ptr, n)?;
        self.gemm(pb, l.up, xs, pb.gu.ptr, n)?;
        self.g.launch(self.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(0), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        // h16 is already f16: dequant (w16 was reused by the gate / up GEMMs) + GEMM directly
        if let Some(m1) = &l.down.m1 {
            self.gemm_m1_f16(pb, l.down, m1, 0, pb.h16.ptr, y, d, n)?;
        } else {
            if let Some((hi, sc, dd)) = l.down.q6.as_ref() {
                let kk = l.down.cols;
                self.g.launch(self.k["dequant_q6p_f16"], ((kk as u32).div_ceil(256), l.down.rows as u32, 1), 256, 0, &[Arg::P(l.down.buf.ptr), Arg::P(hi.ptr), Arg::P(sc.ptr), Arg::P(dd.ptr), Arg::P(pb.w16.ptr), Arg::I(l.down.rows as i32), Arg::I(kk as i32)])?;
            } else {
                let (sdw, sds, sdid) = l.down.ptrs(0);
                self.dequant16(sdid, sdw, sds, pb.w16.ptr, l.down.rows, l.down.cols)?;
            }
            self.gemm_pf_f16(pb, ds_pf_fp16_acc() >= 2, pb.tmp.ptr, pb.h16.ptr, pb.w16.ptr, y, n, inter, d, d)?;
        }
        Ok(())
    }

    /// The router over the `n` rows of the FFN input at `x`: logits into pb.tmp, picks and weights to `sel` / `wts`
    pub(super) fn route(&self, pb: &PrefillBufs, l: &LayerW, x: u64, n: usize, sel: u64, wts: u64, bonus: u64) -> Result<()> {
        let c = &self.m.cfg;
        let d = c.dim;
        // inputs are bf16-rounded, so bf16 x bf16 with f32 accumulation is exact
        let xb = if pb.narrow {
            x
        } else {
            self.g.launch(self.k["to_bf16"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(pb.act16.ptr), Arg::I((n * d) as i32)])?;
            pb.act16.ptr
        };
        self.g.gemm_bf16(xb, l.s.gate_w.buf.ptr, pb.tmp.ptr, n, d, c.n_experts, c.n_experts)?;
        self.route_topk(pb, 0, n, l.s.gate_bias.ptr, sel, wts, bonus)
    }

    /// The router's picks from its logits' rows r0..r0 + n in pb.tmp
    #[allow(clippy::too_many_arguments)]
    pub(super) fn route_topk(&self, pb: &PrefillBufs, r0: usize, n: usize, bias: u64, sel: u64, wts: u64, bonus: u64) -> Result<()> {
        let c = &self.m.cfg;
        let lg = pb.tmp.ptr + (r0 * c.n_experts * 4) as u64;
        self.g.launch(self.k["router_topk"], (n as u32, 1, 1), 32, 0, &[Arg::P(lg), Arg::P(bias), Arg::P(sel), Arg::P(wts), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(bonus)])
    }
}
