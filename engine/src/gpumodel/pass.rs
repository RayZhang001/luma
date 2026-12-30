//! Several decode tokens in one pass: `pass` feeds a token and the drafts behind it at once, `pass_commit` keeps the ones
//! that turned out right, as if only they had been fed. Every row is computed as its own one-token step computes it (the
//! same values summed in the same order: the same bits), but each weight matrix, and each expert the rows share, is read
//! once for all of them. The server drafts from text that repeats (server/draft.rs).
//!
//! What a layer writes for tokens that may be dropped again: the KV ring (staged separately, `pass_ring_store`),
//! compressed rows and index keys (past the counts, which `pass_commit` sets), a pair compressor's carried half (kept in
//! `ck` / `cs` until then), the picks the adaptive tail and LUMA_ROUTE_COUNTS count (`handoff::PassPicks`). The schedule
//! of the tail's switch-ins and KV growth counts tokens: a pass never runs past the next one (`lend_quiet`).
use super::rows::{Carry, Rows, Run, i};
use super::*;
use crate::handoff;

pub use crate::server::draft::PASS_T;

/// LUMA_DRAFT (read once; default on, 0 off): buffers for several-token passes, and the server's drafts. `idle`: the
/// buffers alone, so replies can be compared on the same expert placement
pub fn draft_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_DRAFT").is_ok_and(|v| v == "0"));
    *ON
}

/// What a pass leaves on the host for each row
#[derive(Clone, Copy)]
pub enum RowPost {
    /// its logits (`pass_row`)
    Logits,
    /// a token sampled from the whole vocabulary on the GPU, as `step_sample_full` does (`pass_sampled`)
    Sample { inv_t: f64 },
    /// top 128, optionally with the full-vocabulary exponent sum for nucleus sampling
    TopK { inv_t: Option<f64> },
}

/// where the last pass started, for `pass_commit`
pub(super) struct Undo {
    p0: usize,
    t: usize,
    hist: usize,
    /// every layer's compressed rows and index keys
    counts: Vec<(usize, usize)>,
}

/// Disjoint tail of `GpuModel::eng_host`, pinned for the lifetime of the model (including the readers).
struct Staging {
    ptr: *mut u8,
    bytes: usize,
}

pub(super) struct Pass {
    /// one Engram reader per token
    readers: Vec<engram_io::EngramReader>,
    /// pinned f32s: every token's Engram rows, embedding rows, layer 0's mixes, the window table (i32), logits
    host: Staging,
    /// f32s of one token's Engram rows
    eng_n: usize,
    rows: Rows,
}

impl std::ops::Deref for Pass {
    type Target = Rows;
    fn deref(&self) -> &Rows {
        &self.rows
    }
}

impl Pass {
    /// All device buffers are views of single-slot decode storage. `tiles` is the prefix of attn_part
    /// needed for the pass's sparse attention; small prefills use up to eight rows instead of PASS_T.
    fn new(gm: &mut GpuModel<'_>, m: &'static Model, tiles: usize, logits: Buf) -> Result<Pass> {
        let (g, layers, max_ctx) = (&gm.g, &gm.layers, gm.max_ctx);
        let c = &m.cfg;
        let (t, d) = (PASS_T, c.dim);
        // Keep the address table at the very end, past even prefill's tiles. The indexer can overlap
        // attention (candidate blocks on aux) so its scores, mask and top-k scratch go *after* the
        // pass's tiles. Prefill may overwrite all three, never the table.
        let part = &gm.attn_part;
        let end = part.bytes - (layers.len() * 8).next_multiple_of(512);
        let rings = g.with_carve(part.ptr + end as u64, part.bytes - end, || g.upload(&layers.iter().map(|l| l.window.ptr).collect::<Vec<_>>()))?;
        let (score, keep, scratch) = g.with_carve(part.ptr + tiles as u64, end - tiles, || {
            Ok((g.alloc(t * max_ctx * 4)?, g.alloc(t * max_ctx.div_ceil(c.cand_block))?, g.alloc(topk_scratch_bytes(c, max_ctx, t))?))
        })?;
        // At long contexts the one-token score buffer holds the pass's activations; at short ones
        // there is more room just past the indexer. A pass never overlaps a step or a prefill.
        let start = scratch.ptr + scratch.bytes as u64;
        let left = (part.ptr + end as u64 - start) as usize;
        let (base, capacity) = if left > gm.score.bytes { (start, left) } else { (gm.score.ptr, gm.score.bytes) };
        let n_eng = if m.engram.is_some() { c.engram_layers.len() } else { 0 };
        let eng_w = (c.engram_ngram.max(1) - 1) * c.engram_heads * c.engram_dim;
        let eng_n = n_eng * eng_w;
        // The step's reader only writes the first eng_n values. Limit the step's slices to that
        // prefix too; eng_host still owns and unregisters the entire pinned mapping.
        let bytes = t * (eng_n + d + 24 + c.window + 2 + c.vocab) * 4;
        anyhow::ensure!(eng_n * 4 + bytes <= gm.eng_host.bytes, "pass staging exceeds the Engram buffer");
        gm.eng_host.bytes = eng_n * 4;
        let host = Staging { ptr: unsafe { gm.eng_host.host_ptr().add(gm.eng_host.bytes) }, bytes };
        let readers = if n_eng == 0 {
            vec![]
        } else {
            (0..t).map(|j| engram_io::EngramReader::new(m, unsafe { (host.ptr as *mut f32).add(j * eng_n) }, eng_n)).collect::<Result<_>>()?
        };
        let rows = g.with_carve(base, capacity, || Rows::new(g, c, layers, 0..c.o_groups, (score, keep, scratch), logits, (eng_n, n_eng), rings))?;
        Ok(Pass { readers, host, eng_n, rows })
    }

    /// `n` pinned 4-byte values from `at`
    #[allow(clippy::mut_from_ref)]
    fn host<T: Copy>(&self, at: usize, n: usize) -> &mut [T] {
        assert!(std::mem::size_of::<T>() == 4 && (at + n) * 4 <= self.host.bytes);
        unsafe { std::slice::from_raw_parts_mut((self.host.ptr as *mut T).add(at), n) }
    }
}

impl GpuModel<'_> {
    /// At load: the buffers of several-token passes and of their GEMVs, or why this setup runs without them
    pub(super) fn pass_setup(&mut self) -> Result<Option<&'static str>> {
        let (c, max_ctx) = (&self.m.cfg, self.max_ctx);
        let m1s = |l: &DLayer| [&l.q_a, &l.q_b, &l.kv, &l.o_a, &l.o_b, &l.sh_gate, &l.sh_up, &l.sh_down].map(|w| w.m1.as_ref().map(|m| (m.k2, m.batch)));
        // sparse_attn_tile writes [T][ceil((W+K)/32)][heads][hd+2] f32, K <= idx_topk.
        let row = (c.window + c.idx_topk).div_ceil(32) * c.n_heads * (c.head_dim + 2) * 4;
        let tiles = PASS_T * row;
        let aligned = |n: usize| n.next_multiple_of(512);
        let index = aligned(4 * PASS_T * max_ctx) + aligned(PASS_T * max_ctx.div_ceil(c.cand_block)) + topk_scratch_bytes(c, max_ctx, PASS_T);
        let why = if self.m1s.is_empty() || self.head.m1.as_ref().is_none_or(|m| m.k2 != 12) || !self.layers.iter().all(|l| m1s(l).iter().zip([1, 1, 1, c.o_groups, 1, 1, 1, 1]).all(|(m, b)| *m == Some((12, b)))) {
            "the dense half is not EXL3 6-bit (LUMA_DENSE_EXL3)"
        } else if !self.step_opt || !self.fuse_tail || !self.router_par || self.defer || self.skip_experts || std::env::var_os("LUMA_OLD_ATTN").is_some() {
            "a decode option steps alone support is set"
        } else if self.ablate.iter().any(|a| a[ABL_FFN].is_some()) {
            "LUMA_ABLATE has FFN sites"
        } else if c.hc != 4 || c.dim > 8192 || c.head_dim > 512 || c.window < 2 * PASS_T || c.cand_block != 8 || c.top_k * PASS_T > 32 || self.m.layers.iter().any(|l| l.ratio > 2) {
            "the model's shape"
        } else if (8 * row).max(aligned(tiles) + index) + aligned(c.n_layers * 8) > self.attn_part.bytes
            || PASS_T * (2 * M1_PART + c.vocab * 4) > tiles
        {
            "the model or context needs more than the slot's decode scratch"
        } else {
            // The sparse attention prefix is idle for GEMVs. Main launches are ordered with the tiles;
            // aux GEMVs finish before ev_kv, which the tiles wait for. Both streams' partials must be
            // distinct; each reuses its own step counters (the last split resets them). Logits are
            // written after the last attention, alongside the head's partials.
            let (m1r, logits) = self.g.with_carve(self.attn_part.ptr, tiles, || {
                let buf = |cnt: &Buf| Ok::<_, anyhow::Error>((self.g.alloc(PASS_T * M1_PART)?, Buf::view(cnt.ptr, cnt.bytes)));
                Ok(([buf(&self.m1s[0].1)?, buf(&self.m1s[1].1)?], self.g.alloc(PASS_T * c.vocab * 4)?))
            })?;
            // the model outlives the GpuModel and so the readers
            let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(self.m) };
            self.pass = Some(Pass::new(self, ms, tiles, logits)?);
            self.m1r = Some(m1r);
            return Ok(None);
        };
        Ok(Some(why))
    }

    /// whether the server drafts
    pub fn drafts(&self) -> bool {
        self.pass.is_some() && !std::env::var("LUMA_DRAFT").is_ok_and(|v| v == "idle")
    }

    /// Most tokens `pass` takes at this position (1: steps only). It may still feed fewer (`pass`).
    pub fn pass_most(&self) -> usize {
        match &self.pass {
            Some(_) if self.worker.is_some() && self.exp0.is_some() => PASS_T.min(self.max_ctx - self.pos).max(1),
            _ => 1,
        }
    }

    /// Feeds `tokens[0]` and as many of the drafts after it as may share its pass (up to the next switch-in of the lent
    /// tail or growth of the KV caches, which must fall between the same two tokens as step by step), and returns how
    /// many tokens that was. Row j's result, after tokens[..=j], is logits, a sample or top-K according to `post`;
    /// `draws[j]` is what it samples with. `pass_commit` must follow. After an error the state is lost.
    pub fn pass(&mut self, tokens: &[u32], post: RowPost, draws: &[Draw]) -> Result<usize> {
        self.lend_poll()?;
        let t = tokens.len().min(self.pass_most()).min(self.lend_quiet() + 1);
        self.pass_rows = t;
        if t == 1 {
            self.step_enqueue_mode(tokens[0], match post {
                RowPost::Logits => StepPost::FullLogits,
                RowPost::Sample { inv_t } => StepPost::SampleFull { inv_t, draw: draws[0] },
                RowPost::TopK { inv_t: None } => StepPost::TopK128,
                RowPost::TopK { inv_t: Some(inv_t) } => StepPost::TopK128Sum { inv_t },
            })?;
            self.lend_feed()?;
            match post {
                RowPost::Logits => self.step_finish_sync(tokens[0])?,
                RowPost::Sample { .. } => self.step_finish_sample_full_sync(tokens[0]).map(|_| ())?,
                RowPost::TopK { inv_t: None } => self.step_finish_topk_sync(tokens[0]).map(|_| ())?,
                RowPost::TopK { inv_t: Some(_) } => self.step_finish_topk_sum_sync(tokens[0]).map(|_| ())?,
            }
            return Ok(1);
        }
        let mut p = self.pass.take().expect("pass_most");
        self.pass_undo = Some(Undo { p0: self.pos, t, hist: self.engram_hist.len(), counts: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect() });
        let r = self.pass_run(&mut p, &tokens[..t], post, draws);
        self.pass = Some(p);
        match r {
            Ok(()) => Ok(t),
            Err(e) => {
                self.pass_undo = None;
                self.step_failed();
                Err(e)
            }
        }
    }

    /// The logits after the last pass's token `j` (RowPost::Logits)
    pub fn pass_row(&mut self, j: usize) -> &mut [f32] {
        let v = self.m.cfg.vocab;
        assert!(j < self.pass_rows);
        if self.pass_rows == 1 {
            return &mut self.step_host.as_mut_slice::<f32>()[..v];
        }
        let p = self.pass.as_ref().unwrap();
        p.host(p.host.bytes / 4 - (PASS_T - j) * v, v)
    }

    /// The token sampled after the last pass's token `j` (RowPost::Sample)
    pub fn pass_sampled(&self, j: usize) -> u32 {
        assert!(j < self.pass_rows);
        self.topk_host.as_slice::<i32>()[2 * j] as u32
    }

    /// As with logits, a pass clipped to a single step uses the step's own result buffer.
    fn pass_topk_words(&self, j: usize, n: usize) -> &[u32] {
        assert!(j < self.pass_rows);
        if self.pass_rows == 1 {
            return &self.topk_host.as_slice()[..n];
        }
        let p = self.pass.as_ref().unwrap();
        p.host(p.host.bytes / 4 - (PASS_T - j) * self.m.cfg.vocab, n)
    }

    pub(crate) fn pass_topk(&self, j: usize) -> TopKOut {
        TopKOut::unpack(self.pass_topk_words(j, 2 * GPU_TOPK_K + 1))
    }

    pub(crate) fn pass_topk_sum(&self, j: usize) -> TopKSumOut {
        TopKSumOut::unpack(self.pass_topk_words(j, 2 * GPU_TOPK_K + 4))
    }

    /// The nucleus spills past the top 128 or contains a tie. Fetch only this row.
    pub(crate) fn pass_copy_logits(&mut self, j: usize) -> Result<&mut [f32]> {
        assert!(j < self.pass_rows);
        if self.pass_rows == 1 {
            return self.copy_logits_host();
        }
        let v = self.m.cfg.vocab;
        let ptr = self.pass.as_ref().unwrap().logits.ptr + (j * v * 4) as u64;
        let row = &mut self.step_host.as_mut_slice::<f32>()[..v];
        self.g.dtoh(row, ptr)?;
        self.g.sync()?;
        Ok(row)
    }

    /// Keeps the first `keep` (>= 1) tokens of the last pass, as if only they had been fed. `next`: the token that
    /// follows them, whose Engram rows are read ahead while the caller goes on
    pub fn pass_commit(&mut self, keep: usize, next: u32) -> Result<()> {
        anyhow::ensure!((1..=self.pass_rows).contains(&keep), "pass_commit: {keep} of {} tokens", self.pass_rows);
        let Some(u) = self.pass_undo.take() else { return Ok(()) };
        let p = self.pass.as_ref().unwrap();
        let q = u.p0 + keep;
        Run { p0: u.p0, ..self.run(p, u.t) }.keep(keep)?;
        for (li, l) in self.layers.iter_mut().enumerate() {
            let ratio = self.m.layers[li].ratio.max(1);
            let new = q / ratio - u.p0 / ratio;
            l.n_comp = u.counts[li].0 + if l.comp_cache.is_some() { new } else { 0 };
            l.n_idx = u.counts[li].1 + if l.idx_codes.is_some() { new } else { 0 };
        }
        self.pos = q;
        self.split_keep(u.p0, u.t, keep);
        self.engram_hist.truncate(u.hist + keep);
        if let Some(n) = self.ds.as_mut() {
            n.keep(keep, u.t);
        }
        self.pass_picks.keep(keep, self.lend.as_ref().map(|l| &*l.flag));
        self.lend_advance(keep - 1);
        self.engram_speculate_tok(next);
        Ok(())
    }

    /// The host's part of a pass's start: the token history, the Engram requests and, in pinned memory, the rows' embeddings,
    /// first mixes and window table
    #[allow(clippy::type_complexity)]
    fn pass_begin<'p>(&mut self, p: &'p mut Pass, tokens: &[u32]) -> (&'p Pass, (&'p [f32], &'p [f32], &'p [i32])) {
        let m = self.m;
        let c = &m.cfg;
        let (t, p0, d, w) = (tokens.len(), self.pos, c.dim, c.window);
        self.tokp_ready_pos = usize::MAX;
        let n0 = self.engram_hist.len();
        self.engram_hist.extend(tokens.iter().map(|&tk| c.engram_token_map[tk as usize] as i64));
        for (j, r) in p.readers.iter_mut().take(if t == 1 { 0 } else { t }).enumerate() {
            let e = n0 + j + 1;
            r.request(&self.engram_hist[e.saturating_sub(c.engram_ngram)..e]);
        }
        if let (1, Some(r)) = (t, self.eng_io.as_mut()) {
            // a step's reader, which may have read them already (`engram_speculate_tok`)
            r.request(&self.engram_hist[self.engram_hist.len().saturating_sub(c.engram_ngram)..]);
        }
        let p = &*p;
        // each token's window rows, oldest first: the ring's slots before the pass, the pass's own rows behind the ring
        let at = PASS_T * (p.eng_n + d + 24);
        let tab: &mut [i32] = p.host(at, PASS_T * (w + 2));
        for (j, row) in tab.chunks_mut(w).take(t).enumerate() {
            for (k, v) in row.iter_mut().enumerate() {
                let pos = p0 + j + 1 + k;
                *v = if pos < w { -1 } else if pos - w >= p0 { (w + pos - w - p0) as i32 } else { ((pos - w) % w) as i32 };
            }
        }
        for j in 0..t {
            tab[PASS_T * w + j] = (p0 + j + 1) as i32;
            tab[PASS_T * (w + 1) + j] = ((p0 + j + 1) / 2) as i32;
        }
        let emb: &mut [f32] = p.host(PASS_T * p.eng_n, t * d);
        emb.chunks_mut(d).zip(tokens).for_each(|(e, &tk)| m.embed.dequant(tk as usize, e));
        let mix: &mut [f32] = p.host(PASS_T * (p.eng_n + d), t * 24);
        mix.iter_mut().enumerate().for_each(|(k, v)| *v = if k % 24 == 0 { 1.0 } else { 0.0 });
        (p, (emb, mix, tab))
    }

    fn pass_run(&mut self, p: &mut Pass, tokens: &[u32], post: RowPost, draws: &[Draw]) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (t, p0, d) = (tokens.len(), self.pos, c.dim);
        self.g.bind();
        if let Some(n) = self.ds.as_mut() {
            n.room(&self.g, p0, t)?;
        }
        let (p, (emb, mix, tab)) = self.pass_begin(p, tokens);
        if self.split.is_some() {
            self.split_layers(p, t, (emb, mix, tab), &|s, e, kv| s.pass_engram(p, e, t, kv))?;
        } else {
            self.g.htod(p.tab.ptr, tab)?;
            self.g.htod(p.x.ptr, emb)?;
            self.g.launch(self.k["hc_bcast"], ((d as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(p.x.ptr), Arg::P(p.h.ptr), i(d), i(c.hc)])?;
            self.g.htod(p.mix_f.ptr, mix)?;
            let mut collapsed = false;
            for li in 0..c.n_layers {
                self.ds_feature(li, p.h.ptr, t)?;
                collapsed = self.pass_layer(p, li, t, collapsed)?;
            }
        }
        if let Some(n) = self.ds.as_mut() {
            n.read(t);
        }
        self.head_rows(p.x.ptr, p.logits.ptr, t)?;
        let v = c.vocab;
        match post {
            RowPost::Logits => self.g.dtoh(p.host::<f32>(p.host.bytes / 4 - PASS_T * v, t * v), p.logits.ptr)?,
            RowPost::Sample { inv_t } => {
                self.post_sample_full(p.logits.ptr, inv_t, &draws[..t])?;
            }
            RowPost::TopK { inv_t } => {
                for j in 0..t {
                    let (ptr, words) = self.post_topk(p.logits.ptr + (j * v * 4) as u64, inv_t)?;
                    self.g.dtoh(p.host::<u32>(p.host.bytes / 4 - (PASS_T - j) * v, words), ptr)?;
                }
            }
        }
        self.seq_base += c.n_layers as u32;
        // LUMA_LEND: the next batch of the tail's upload, while the pass runs
        self.lend_feed()?;
        self.g.sync()?;
        if !self.warned_nan {
            let nf = |j: usize| match post {
                RowPost::Logits => has_non_finite(p.host(p.host.bytes / 4 - (PASS_T - j) * v, v)),
                RowPost::Sample { .. } => self.topk_host.as_slice::<i32>()[2 * j + 1] != 0,
                RowPost::TopK { .. } => p.host::<u32>(p.host.bytes / 4 - (PASS_T - j) * v + 2 * GPU_TOPK_K, 1)[0] != 0,
            };
            if let Some(j) = (0..t).find(|&j| nf(j)) {
                self.warned_nan = true;
                eprintln!("warning: non-finite logits at position {} (token {}); the routers fall back to valid experts", p0 + j + 1, tokens[j]);
            }
        }
        Ok(())
    }

    /// As `engram`: Engram layer `e`'s rows, once read, and their projections to `kv`, on the side stream beside the layers before
    fn pass_engram(&self, p: &Pass, e: usize, t: usize, kv: u64) -> Result<()> {
        let c = &self.m.cfg;
        let (n, kvn) = (p.eng_n / c.engram_layers.len(), (c.hc + 1) * c.dim);
        let rows = p.eng.ptr + (e * PASS_T * n * 4) as u64;
        if let (1, Some(r)) = (t, self.eng_io.as_ref().filter(|_| self.split.is_some())) {
            r.wait(e)?;
            self.g.htod_side(rows, &self.eng_host.as_slice::<f32>()[e * n..(e + 1) * n])?;
        } else {
            for (j, r) in p.readers.iter().take(t).enumerate() {
                r.wait(e)?;
                self.g.htod_side(rows + (j * n * 4) as u64, p.host::<f32>(j * p.eng_n + e * n, n))?;
            }
        }
        let kw = self.layers[c.engram_layers[e]].engram_kv.as_ref().unwrap();
        anyhow::ensure!(kw.rows == kvn, "Engram projection with {} rows, {kvn} expected", kw.rows);
        self.gemv_rows_on(true, kw, 0, kvn, rows, kv, t)
    }

    /// LUMA_SPLIT: a step, as a pass of one row that is kept. `end(self, x)` runs the head on x and moves the position on
    pub(super) fn split_step(&mut self, token: u32, end: impl FnOnce(&mut Self, u64) -> Result<()>) -> Result<()> {
        self.g.bind();
        anyhow::ensure!(self.pos < self.max_ctx, "context full");
        self.ensure_kv(self.pos + 1)?;
        if let Some(n) = self.ds.as_mut() {
            n.room(&self.g, self.pos, 1)?;
        }
        let mut p = self.pass.take().expect("LUMA_SPLIT's pass buffers");
        let r = (|| {
            let p0 = self.pos;
            let (p, inputs) = self.pass_begin(&mut p, &[token]);
            self.split_layers(p, 1, inputs, &|s, e, kv| s.pass_engram(p, e, 1, kv))?;
            end(self, p.x.ptr)?;
            Run { p0, ..self.run(p, 1) }.keep(1)?;
            for (l, r) in self.layers.iter_mut().zip(&self.m.layers) {
                let n = (p0 + 1) / r.ratio.max(1);
                l.n_comp = if l.comp_cache.is_some() { n } else { 0 };
                l.n_idx = if l.idx_codes.is_some() { n } else { 0 };
            }
            self.split_keep(p0, 1, 1);
            if let Some(n) = self.ds.as_mut() {
                n.read(1);
            }
            Ok(())
        })();
        self.pass = Some(p);
        r
    }

    /// this GPU's dense half over the pass `p` of `t` rows at `pos`
    pub(super) fn run<'a>(&'a self, p: &'a Pass, t: usize) -> Run<'a> {
        Run {
            kit: self.kit(),
            m: self.m,
            layers: &self.layers,
            cut: None,
            groups: 0..self.m.cfg.o_groups,
            r: &p.rows,
            attn_part: self.attn_part.ptr,
            tmp2: self.tmp2.ptr,
            freqs: (self.freqs.0.ptr, self.freqs.1.ptr),
            topk: &self.topk,
            ev: self.pass_events(),
            p0: self.pos,
            t,
        }
    }

    fn pass_events(&self) -> rows::Events {
        rows::Events { fork: self.ev_fork, mix: self.ev_mix, iq: self.ev_iq, kv: self.ev_kv }
    }

    /// Layer `li` of a pass, as `step_layer`. `collapsed`: x already holds the layer's normed input; returns the next one's
    fn pass_layer(&mut self, p: &Pass, li: usize, t: usize, collapsed: bool) -> Result<bool> {
        let c = &self.m.cfg;
        let d = c.dim;
        if let Some(e) = c.engram_layers.iter().position(|&x| x == li).filter(|_| !p.readers.is_empty()) {
            let kvn = (c.hc + 1) * d;
            let kv = p.eng_kv.ptr + (e * PASS_T * kvn * 4) as u64;
            self.pass_engram(p, e, t, kv)?;
            let l = &self.layers[li];
            self.g.record(self.eng_ev[e], true)?;
            self.g.wait(self.eng_ev[e], false)?;
            self.ablate_rows(li, ABL_ENGRAM, kv + (c.hc * d * 4) as u64, t, kvn, false, false)?;
            self.g.launch(self.k["engram_gate_t"], (c.hc as u32, t as u32, 1), 1024, 0, &[Arg::P(p.h.ptr), Arg::P(kv), Arg::P(l.engram_qk.as_ref().unwrap().ptr), i(d), Arg::F(c.eps)])?;
        }
        if !collapsed {
            self.g.launch(self.k["hc_pre_rms_rows"], (t as u32, 1, 1), 1024, 0, &[Arg::P(p.h.ptr), Arg::P(p.mix_f.ptr), Arg::P(self.layers[li].attn_norm.ptr), Arg::P(p.x.ptr), i(d), Arg::F(c.eps)])?;
        }
        let mut carry = Carry { comp_src: self.comp_src, idxk_src: self.idxk_src, topk_k: self.topk_k };
        self.run(p, t).attention(li, &mut carry)?;
        (self.comp_src, self.idxk_src, self.topk_k) = (carry.comp_src, carry.idxk_src, carry.topk_k);
        let l = &self.layers[li];
        let v = self.ablate.get(li).and_then(|s| s[ABL_ATTN].as_ref()).filter(|_| self.ablate_on).map_or(0, |b| b.ptr);
        let hx = self.xch_dev.0 + handoff::X as u64;
        let cl = self.tail_cl();
        self.g.launch_cluster(self.k[if cl { "ablate_tail_cl" } else { "ablate_post_pre_norm_rows" }], (if cl { 8 * t as u32 } else { t as u32 }, 1, 1), if cl { 128 } else { 1024 }, 0, &[Arg::P(p.h.ptr), Arg::P(p.a.ptr), Arg::P(v), Arg::P(p.mix_a.ptr), Arg::P(l.ffn_norm.ptr), Arg::P(p.x.ptr), Arg::P(hx), i(d), Arg::F(c.eps)], if cl { 8 } else { 1 })?;
        self.run(p, t).ffn_side(li)?;
        self.enqueue_xg_layer(li, t)?;
        self.g.bind();
        let collapse = li + 1 == c.n_layers || !c.engram_layers.contains(&(li + 1));
        self.pass_moe(p, li, t, collapse)?;
        Ok(collapse)
    }

    /// as `moe_fast` and the layer's tail; `collapse`: x becomes the next layer's normed input (or the head's)
    fn pass_moe(&mut self, p: &Pass, li: usize, t: usize, collapse: bool) -> Result<()> {
        let c = &self.m.cfg;
        let (d, inter, ne) = (c.dim, c.inter, c.n_experts);
        let seq = self.seq_base + li as u32 + 1;
        let (sel, wts) = (self.tmp2.ptr, self.tmp2.ptr + 256);
        let d0 = self.xch_dev.0;
        let l = &self.layers[li];
        let nthr = ((ne + 31) & !31) as u32;
        let sh_mode = self
            .sh_stream
            .as_ref()
            .filter(|_| {
                self.exp0.is_some()
                    && self.la_pred.is_none()
                    && l.gate_w.m1.is_none()
                    && self.layers.get(li + 1).is_none_or(|n| n.gate_w.m1.is_none())
                    && l.sh_gate.m1.is_some()
                    && l.sh_up.m1.is_some()
                    && l.sh_down.m1.is_some()
                    && 16384 + 3 * t * inter * 4 <= self.tmp.bytes
            })
            .map_or(0, |s| s.3);
        if sh_mode == 2 {
            self.shared_side(li, p.x.ptr, p.a.ptr, t, true)?;
        }
        let lane = self.pass_lanes();
        let tword = t as i32 | if lane { handoff::NTOK_LANE } else { 0 };
        static ROUTER_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_ROUTER_FUSE").is_ok_and(|v| v == "0"));
        let fuse_gate = *ROUTER_FUSE && l.gate_w.ty == GType::BF16 && l.gate_w.m1.is_none() && !l.gate_w.q8r && l.gate_w.q6.is_none() && ne <= 512 && d % 4 == 0 && t <= 4;
        if fuse_gate {
            self.g.launch(self.k["gemv_bf16_router_pub_rows"], (ne as u32, 1, 1), 128, 0, &[Arg::P(l.gate_w.buf.ptr), Arg::P(p.x.ptr), Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(sel), Arg::P(wts), i(ne), i(d), i(c.top_k), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li)), Arg::P(d0), Arg::I(seq as i32), Arg::I(tword), Arg::P(self.router_cnt.ptr)])?;
        } else {
            self.gemv_t(&l.gate_w, p.x.ptr, self.tmp.ptr, t)?;
            self.g.launch(self.k["router_publish_rows_nox"], (1, 1, 1), nthr, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(sel), Arg::P(wts), i(ne), i(c.top_k), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li)), Arg::P(d0), Arg::I(seq as i32), Arg::I(tword)])?;
        }
        self.pass_routed(p, li, t, seq)?;
        if sh_mode == 1 {
            self.shared_side(li, p.x.ptr, p.a.ptr, t, false)?;
        }
        self.exp0.as_ref().unwrap().run_device_fast(&self.g, li, sel, wts, c.top_k, t, p.x.ptr, self.out0.ptr)?;
        let (l2pf, early) = self.l2pf_when(li);
        if l2pf && early {
            self.l2_prefetch_attn(li + 1)?;
        }
        if sh_mode > 0 {
            let jn = self.sh_stream.as_ref().unwrap().1;
            self.g.wait(jn, false)?;
        } else {
            let l = &self.layers[li];
            let (g, u, hm) = (self.tmp.ptr, self.tmp.ptr + (t * inter * 4) as u64, self.tmp.ptr + (2 * t * inter * 4) as u64);
            self.shared_gate_up(l, p.x.ptr, g, u, t)?;
            self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(g), Arg::P(u), i(inter), Arg::P(0), Arg::P(hm), i(inter), Arg::F(c.swiglu_limit)])?;
            self.gemv_t(&l.sh_down, hm, p.a.ptr, t)?;
        }
        if l2pf && !early {
            self.l2_prefetch_attn(li + 1)?;
        }
        if li + 1 == c.n_layers {
            self.ds_ahead(t)?;
        }
        self.hc_join()?;
        let use1 = self.n_xg();
        let (nw, round) = if li + 1 < c.n_layers { (self.layers[li + 1].attn_norm.ptr, 1) } else { (self.out_norm.ptr, 0) };
        if self.tail_cl() {
            // (waits for both flags in its kernel)
            return self.g.launch_cluster(self.k["combine_tail_cl"], (8 * t as u32, 1, 1), 128, 0, &[Arg::P(p.a.ptr), Arg::P(self.out0.ptr), Arg::P(d0), i(d), Arg::I(use1 as i32), Arg::P(p.h.ptr), Arg::P(p.mix_f.ptr), Arg::P(nw), Arg::P(p.x.ptr), Arg::F(c.eps), Arg::I(round), Arg::I(collapse as i32), Arg::I(seq as i32)], 8);
        }
        self.xg_wait(seq)?;
        self.flag_wait(d0 + handoff::CPU as u64, seq)?;
        self.g.launch(self.k["combine_post_pre_norm_rows"], (t as u32, 1, 1), 1024, 0, &[Arg::P(p.a.ptr), Arg::P(self.out0.ptr), Arg::P(d0), i(d), Arg::I(1), Arg::I(use1 as i32), Arg::P(p.h.ptr), Arg::P(p.mix_f.ptr), Arg::P(nw), Arg::P(p.x.ptr), Arg::F(c.eps), Arg::I(round), Arg::I(collapse as i32)])
    }

    /// the lane runs beside passes
    pub(super) fn pass_lanes(&self) -> bool {
        self.gpu_lane.is_some() && self.lane_tab.is_some() && handoff::lane_dplan_on() && handoff::lane_span2_on()
    }

    /// Once layer `li`'s picks are out: the lane, and the guesses at the next layer's for the CPU
    pub(super) fn pass_routed(&mut self, p: &Pass, li: usize, t: usize, seq: u32) -> Result<()> {
        static ROUTER_FUSE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !std::env::var("LUMA_ROUTER_FUSE").is_ok_and(|v| v == "0"));
        let c = &self.m.cfg;
        let (d, ne) = (c.dim, c.n_experts);
        let d0 = self.xch_dev.0;
        let nthr = ((ne + 31) & !31) as u32;
        if self.pass_lanes() {
            self.pass_lane(p, li, t, self.tmp2.ptr, seq)?;
        }
        // the lookahead: every row's guesses at layer li + 1's picks, merged
        if self.lookahead && li + 1 < c.n_layers {
            let k = handoff::lookahead_k().min(64 / t);
            let ln = &self.layers[li + 1];
            let kpub = (t * k).min(handoff::PRED_ROWS_K);
            let la_bf16 = *ROUTER_FUSE && ln.gate_w.ty == GType::BF16 && ln.gate_w.m1.is_none() && !ln.gate_w.q8r && ln.gate_w.q6.is_none() && d % 4 == 0 && t <= 4 && ne <= 512;
            let lp_ok = self.la_pred.as_ref().is_none_or(|lp| lp.v[li].ty == GType::BF16 && lp.v[li].m1.is_none());
            if la_bf16 && lp_ok {
                let corr = if let Some(lp) = self.la_pred.as_ref() {
                    let (t1, t2) = (lp.scratch.ptr, lp.scratch.ptr + (4 * lp.r * t) as u64);
                    self.g.launch(self.k["gemv_bf16_pair_rows"], ((ne + lp.r) as u32, 1, 1), 128, 0, &[Arg::P(ln.gate_w.buf.ptr), Arg::P(lp.v[li].buf.ptr), Arg::P(p.x.ptr), Arg::P(p.la.ptr), Arg::P(t1), i(ne), i(lp.r), i(d), i(t)])?;
                    self.gemv_t(&lp.u[li], t1, t2, t)?;
                    t2
                } else {
                    self.gemv_t(&ln.gate_w, p.x.ptr, p.la.ptr, t)?;
                    0u64
                };
                self.g.launch(self.k["lookahead_pub_rows"], (1, 1, 1), nthr, 0, &[Arg::P(p.la.ptr), Arg::P(corr), Arg::P(ln.gate_bias.ptr), i(ne), i(k), i(kpub), Arg::P(self.bonus_ptr(li + 1)), Arg::P(d0), Arg::I(seq as i32), i(t)])?;
            } else {
                let pidx = self.tmp2.ptr + 2048;
                self.gemv_t(&ln.gate_w, p.x.ptr, p.la.ptr, t)?;
                if let Some(lp) = self.la_pred.as_ref() {
                    let (t1, t2) = (lp.scratch.ptr, lp.scratch.ptr + (4 * lp.r * t) as u64);
                    self.gemv_t(&lp.v[li], p.x.ptr, t1, t)?;
                    self.gemv_t(&lp.u[li], t1, t2, t)?;
                    self.g.launch(self.k["add_inplace"], (((t * ne) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(p.la.ptr), Arg::P(t2), i(t * ne)])?;
                }
                self.route_topk(t, p.la.ptr, ln.gate_bias.ptr, pidx, pidx + 256, k, self.bonus_ptr(li + 1))?;
                self.g.launch(self.k["publish_pred_rows"], (1, 1, 1), 32, 0, &[Arg::P(pidx), i(t), i(k), i(kpub), Arg::P(d0), Arg::I(seq as i32)])?;
            }
        }
        Ok(())
    }

    /// LUMA_LANE beside a pass's CPU experts: as a step's with two experts, each on its own token's input
    fn pass_lane(&mut self, p: &Pass, li: usize, t: usize, sel: u64, seq: u32) -> Result<()> {
        let c = &self.m.cfg;
        let (d, inter, nb) = (c.dim, c.inter, c.inter / 256);
        let plan = self.gpu_lane.as_ref().unwrap().ptr;
        let xp = plan + 256;
        let (xd, xs) = (xp + (8 * d) as u64, xp + (8 * d + 16 * (d / 256)) as u64);
        let (atab, btab) = self.lane_tab.as_ref().map(|(a, b)| (a.ptr, b.ptr)).unwrap();
        let (t0, t1) = self.exp0.as_ref().unwrap().cur_tabs();
        let g1m = self.g1_lend.as_ref().filter(|x| x.mask_active).map_or(0, |x| x.g0_mask_buf.ptr);
        let d0 = self.xch_dev.0;
        self.aux_fork()?;
        self.on_aux(|s| {
            s.g.launch(s.k["lane_plan_rows"], (1, 1, 1), 32, 0, &[Arg::P(sel), Arg::P(t0), Arg::P(t1), Arg::P(atab), Arg::P(btab), Arg::P(g1m), i(li), i(c.n_experts), i(c.top_k), i(nb), Arg::P(plan), i(t)])?;
            s.g.launch(s.k["lane_prep_rows"], ((2 * (d / 256)).div_ceil(4) as u32, 2, 1), 128, 0, &[Arg::P(plan), Arg::P(p.x.ptr), i(d), i(inter), Arg::P(xp), Arg::P(xd), Arg::P(xs)])?;
            s.g.launch(s.k["lane_gemv_span2"], ((8 * nb) as u32, 2, 2), 32, 0, &[Arg::P(plan), Arg::P(xp), Arg::P(xd), Arg::P(xs), i(d), i(nb), Arg::P(d0 + handoff::lane_out_off(d) as u64)])?;
            s.g.launch(s.k["lane_publish"], (1, 1, 1), 1, 0, &[Arg::P(d0), i(handoff::LANE), Arg::I(seq as i32)])
        })
    }
}
