//! LUMA_PF_ROWS: a long chunk's layers below `cand_layer` on all cards (shard.rs: card 0 is GPU0, card i expert GPU i - 1), each
//! with its own rows of the chunk: attention, compressor, indexer, router, shared expert, Engram and the streams.
//!
//! What a card's rows need of the others' crosses through pinned memory: the window before its first row, and in a
//! `kv_sources` layer all compressed latents and index keys, which every card puts into its caches; those therefore end
//! as GPU0's do. The FFN inputs of all rows go to every card for its routed experts, the sums back (cards_moe.rs).
//!
//! The chunk's rows go through a layer in two batches, of which each card has a half: first the later half of its rows,
//! last rows first, then the other. So the first batch's sums travel while the experts compute the second one's, and those
//! while the next layer's attention is at the first batch.
//!
//! Layers from `cand_layer` on see only the end of a prompt: GPU0 runs them alone on those rows.
use super::*;
use crate::gpu::{BgStream, Event, HostBuf};

/// Rows a card's share of a chunk is a multiple of (but the last one's), and the rows of a pass
pub(super) const GRAIN: usize = 1024;

/// LUMA_PF_ROWS=1 (read once; default off): see the module. Needs LUMA_SPLIT's cards
pub(in crate::gpumodel) fn rows_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_ROWS").is_ok_and(|v| v == "1"));
    *ON
}

/// LUMA_PF_ROWS_MIN (read once; default 8192): the shortest chunk whose rows are dealt over the cards
pub(super) fn rows_min() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("LUMA_PF_ROWS_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(8192).max(8 * GRAIN));
    *N
}

/// The chunk rows cards 0..`of` take of `tn`: card c has cuts[c]..cuts[c + 1]
fn cuts(tn: usize, of: usize) -> Vec<usize> {
    let units = tn.div_ceil(GRAIN);
    (0..=of).map(|c| (units * c / of * GRAIN).min(tn)).collect()
}

/// The most rows a card has of a chunk of `t`
fn share(t: usize, of: usize) -> usize {
    t.div_ceil(GRAIN).div_ceil(of) * GRAIN
}

/// The batches a layer's rows go in
pub(super) const BATCHES: usize = 2;

/// A pass of a card: its rows a..a + n, in batch `b`, whose rows (all cards') they are at v..v + n of; `id` counts the
/// passes of all cards
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Pass {
    pub a: usize,
    pub n: usize,
    pub b: usize,
    pub v: usize,
    pub id: usize,
}

/// Each card's passes in the order they run, and the rows of each batch, for the shares `cuts`
fn passes(cuts: &[usize]) -> (Vec<Vec<Pass>>, [usize; BATCHES]) {
    let (mut all, mut size, mut id) = (vec![vec![]; cuts.len() - 1], [0; BATCHES], 0);
    for b in 0..BATCHES {
        for (c, ps) in all.iter_mut().enumerate() {
            let n = cuts[c + 1] - cuts[c];
            // the first batch: whole passes up to the last row
            let mid = n - n.div_ceil(GRAIN).div_ceil(2) * GRAIN;
            let (lo, hi) = if b == 0 { (mid, n) } else { (0, mid) };
            let mut e = hi;
            while e > lo {
                let a = lo.max(e.saturating_sub(GRAIN));
                ps.push(Pass { a, n: e - a, b, v: size[b] + a - lo, id });
                (e, id) = (a, id + 1);
            }
            size[b] += hi - lo;
        }
    }
    (all, size)
}

/// The most rows of a batch of a chunk of `t`
fn batch_rows(t: usize, of: usize) -> usize {
    t / 2 + of * GRAIN
}

/// A card's buffers for the rows of all cards, with its `PrefillBufs`
pub(super) struct AllRows {
    /// the FFN inputs, bf16, batch after batch; then, a batch's experts done, their sums
    pub x: Buf,
    /// [2][rows x picks]: each expert's rows, their weights
    pub idx: Buf,
    /// where the other cards' sums land: a pass of bf16 rows
    pub land: Buf,
    /// the experts' scratch, over what only the attention and the shared expert use: transformed inputs, gate, up, hidden rows,
    /// outputs, two experts' matrices, a batch's sums
    pub act: u64,
    pub gg: u64,
    pub gu: u64,
    pub h16: u64,
    pub go: u64,
    pub w16: u64,
    pub out: u64,
    #[allow(dead_code)] // (owns what did not fit there)
    more: Vec<Buf>,
}

/// rows of an expert's pass
pub(super) const EXPERT_SUB: usize = 2048;

impl AllRows {
    pub(super) fn new(g: &Gpu, m: &Model, chunk: usize, scratch: (u64, u64)) -> Result<AllRows> {
        let c = &m.cfg;
        let (d, inter, s) = (c.dim, c.inter, EXPERT_SUB);
        let (mut at, mut more) = (scratch.0, vec![]);
        let mut over = |bytes: usize| -> Result<u64> {
            let p = at.next_multiple_of(512);
            if p + bytes as u64 <= scratch.1 {
                at = p + bytes as u64;
                return Ok(p);
            }
            more.push(g.alloc(bytes)?);
            Ok(more.last().unwrap().ptr)
        };
        let out = over(batch_rows(chunk, 4) * d * 4)?;
        let (act, gg, gu, h16, go, w16) = (over(2 * s * d * 2)?, over(s * inter * 4)?, over(s * inter * 4)?, over(s * inter * 2)?, over(s * d * 4)?, over(2 * 3 * inter * d)?);
        Ok(AllRows { x: g.alloc(chunk * d * 2)?, idx: g.alloc(2 * chunk * c.top_k * 4)?, land: g.alloc(GRAIN * d * 2 + 4096)?, act, gg, gu, h16, go, w16, out, more })
    }
}

/// What a card has for this besides the weights and caches of shard.rs
pub(super) struct Side {
    /// its kernels, and where its `PrefillBufs` are carved: cards 1..
    k: HashMap<&'static str, crate::gpu::Kernel>,
    slab: Option<Buf>,
    topk: crate::topk::TopK,
    freqs: Option<(Buf, Buf)>,
    /// one layer's whole matrices, their copy's events: there, and read for the last time
    mats: Option<Buf>,
    ev_mats: Event,
    ev_mats_free: Event,
    /// streams: copies of the layer's matrices; of the experts; the FFN inputs out and in; the sums out and in, with the end of the FFN half;
    /// the experts' up products
    mat: BgStream,
    pub up: BgStream,
    xout: BgStream,
    xin: BgStream,
    pub sums: BgStream,
    pub tail: BgStream,
    pub gu: BgStream,
    /// what other rows read of this card's is in pinned memory
    ev_shared: Event,
    /// per batch: its picks are on the host
    pub ev_route: [Event; BATCHES],
    /// the shared expert's rows are in `PrefillBufs::a`; per batch, this card's experts' too
    pub ev_ffn: Event,
    pub ev_own: [Event; BATCHES],
    /// per batch: every row's FFN input is in `AllRows::x`; that place is free again
    pub ev_x: [Event; BATCHES],
    pub ev_free: [Event; BATCHES],
    /// the layer's staged experts are done with
    pub ev_staged: Event,
    pub ev_gx: Event,
    pub ev_gu: Event,
    pub ev_w: [Event; 2],
    pub ev_wfree: [Event; 2],
    /// per staged expert: it is there
    pub ev_stage: Vec<Event>,
    /// per pass of any card: this card's sums of its rows are in pinned memory
    pub ev_sum: Vec<Event>,
    ev_eng: [Event; 2],
    /// GPU0's sums' and all cards' index's pinned memory
    pub out: Option<HostBuf>,
    pub idx: HostBuf,
}

pub(in crate::gpumodel) struct Cards {
    pub(super) side: Vec<Side>,
    tmax: usize,
    /// per pass, on its card: the FFN input is made; it is in pinned memory; the FFN half is done
    ev_made: Vec<Vec<Event>>,
    pub(super) ev_out: Vec<Vec<Event>>,
    pub(super) ev_tail: Vec<Vec<Event>>,
    /// [card][window][head_dim] bf16: the last window rows of each card's
    win: HostBuf,
    /// a chunk's compressed rows, then its index keys' codes, then their units
    lat: HostBuf,
    /// [card][2][head_dim] f32: the pair compressor's half after the card's rows
    state: HostBuf,
    /// [2 slots] of the distinct Engram rows on their way to all cards, bf16
    eng: HostBuf,
    /// the Engram projections, FP8 then scales, by Engram layer: (offset, bytes, scales' bytes)
    proj: HostBuf,
    proj_at: Vec<(usize, usize, usize)>,
    /// bytes the buffers of a card take, by (rows, score positions)
    need: std::cell::RefCell<HashMap<(usize, usize), usize>>,
    /// LUMA_PROF=cards: per card and layer, `At`'s events
    at: Vec<Vec<[Event; At::N]>>,
    /// and the host's: seconds by what it did, since when
    pub(super) host: std::cell::RefCell<(std::collections::BTreeMap<&'static str, f64>, Option<std::time::Instant>)>,
    /// every expert is on a GPU or in RAM, and of a kind `expert_i8` runs
    fast: std::cell::OnceCell<bool>,
}

/// LUMA_PROF=cards (read once): where a card's time in a layer goes, by timed events and without waiting for the GPUs, as the
/// other values do
fn time_cards() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_PROF").is_ok_and(|v| v == "cards"));
    *ON
}

/// Points of a layer on a card's main stream, `Tail` on its tail stream
#[derive(Clone, Copy)]
pub(super) enum At {
    Start,
    Routed0,
    Routed1,
    Shared,
    Inputs0,
    Experts0,
    Inputs1,
    Experts1,
    Tail,
}

impl At {
    const N: usize = At::Tail as usize + 1;
}

/// staged experts a card has at most, and the least memory for them
const STAGED: usize = 384;
const STAGE_BYTES: usize = 448 << 20;

/// One chunk's run: the cards' buffers (cards 1..), rows and passes
pub(super) struct Run<'a> {
    pub s: &'a Cards,
    pb: Vec<PrefillBufs>,
    /// per card: memory for staged experts, (address, bytes)
    pub stage: Vec<(u64, usize)>,
    pub cuts: Vec<usize>,
    pub passes: Vec<Vec<Pass>>,
    /// the rows of each batch
    pub size: [usize; BATCHES],
    pub p0: usize,
    pub tn: usize,
}

impl Run<'_> {
    /// LUMA_PROF=cards: the host has done `what` since the last call
    pub(super) fn host(&self, what: &'static str) {
        if time_cards() {
            let mut h = self.s.host.borrow_mut();
            let now = std::time::Instant::now();
            if let Some(t) = h.1.replace(now) {
                *h.0.entry(what).or_default() += (now - t).as_secs_f64() * 1e3;
            }
        }
    }

    pub(super) fn cards(&self) -> usize {
        self.cuts.len() - 1
    }
    pub(super) fn pb<'b>(&'b self, pb: &'b PrefillBufs, i: usize) -> &'b PrefillBufs {
        if i == 0 { pb } else { &self.pb[i - 1] }
    }
    /// where batch `b`'s rows begin among all
    pub(super) fn base(&self, b: usize) -> usize {
        self.size[..b].iter().sum()
    }
    /// card `i`'s own rows of batch `b`: the first, how many, and where they are in the batch
    pub(super) fn mine(&self, i: usize, b: usize) -> (usize, usize, usize) {
        let mut ps = self.passes[i].iter().filter(|p| p.b == b);
        let Some(first) = ps.next() else { return (0, 0, 0) };
        ps.fold((first.a, first.n, first.v), |(_, n, _), p| (p.a, n + p.n, p.v))
    }
    /// card `i`'s chunk rows below `end`
    fn below(&self, i: usize, end: usize) -> (usize, usize) {
        (self.cuts[i].min(end), self.cuts[i + 1].min(end))
    }
}

/// a layer's matrices side by side, each at a 512-byte border
fn layer_bytes(h: &[shard::HostMat; 8]) -> usize {
    h.iter().map(|m| m.bytes.next_multiple_of(512)).sum()
}

impl Cards {
    /// The cards' streams, pinned memory and buffers for chunks of up to `tmax` rows; `gpus`: every card. Before the experts take
    /// the rest of the memory
    pub fn new(gpus: &[&Gpu], m: &Model, host: &shard::HostDense, tmax: usize) -> Result<Cards> {
        let c = &m.cfg;
        let of = gpus.len();
        let own = share(tmax, of);
        let (hd, w) = (c.head_dim, c.window);
        let n = own / GRAIN + 1;
        let (mut side, mut evs) = (vec![], [vec![], vec![], vec![]]);
        for (i, g) in gpus.iter().enumerate() {
            g.bind();
            let ev = |n: usize| (0..n).map(|_| g.event()).collect::<Result<Vec<_>>>();
            let two = || Ok::<_, anyhow::Error>([g.event()?, g.event()?]);
            let mut k = HashMap::new();
            let (mut slab, mut mats, mut freqs) = (None, None, None);
            if i > 0 {
                for &n in KERNELS {
                    k.insert(n, g.kernel(n)?);
                }
                slab = Some(g.alloc((extent(g, || card_bufs(g, m, tmax, of, 1 << 17))? + STAGE_BYTES).next_multiple_of(2 << 20))?);
                mats = Some(g.alloc(host.mats.iter().map(layer_bytes).max().unwrap_or(1))?);
                freqs = Some((g.upload(&m.ropes.0.freqs)?, g.upload(&m.ropes.1.freqs)?));
            }
            evs.iter_mut().try_for_each(|e| Ok::<_, anyhow::Error>(e.push(ev(n)?)))?;
            side.push(Side {
                k,
                slab,
                topk: crate::topk::TopK::new(g)?,
                freqs,
                mats,
                ev_mats: g.event()?,
                ev_mats_free: g.event()?,
                mat: g.bg_stream()?,
                up: g.bg_stream()?,
                xout: g.hi_stream()?,
                xin: g.hi_stream()?,
                sums: g.hi_stream()?,
                tail: g.hi_stream()?,
                gu: g.hi_stream()?,
                ev_shared: g.event()?,
                ev_route: two()?,
                ev_ffn: g.event()?,
                ev_own: two()?,
                ev_x: two()?,
                ev_free: two()?,
                ev_staged: g.event()?,
                ev_gx: g.event()?,
                ev_gu: g.event()?,
                ev_w: two()?,
                ev_wfree: two()?,
                ev_stage: ev(STAGED)?,
                ev_sum: ev(of * n)?,
                ev_eng: two()?,
                out: if i == 0 { Some(HostBuf::new(tmax * c.dim * 2)?) } else { None },
                idx: HostBuf::new(2 * tmax * c.top_k * 4)?,
            });
        }
        let g = gpus[0];
        g.bind();
        // the projections as GPU0 has them (`up_engram`)
        let (mut blobs, mut proj_at, mut at) = (vec![], vec![], 0);
        for &li in &c.engram_layers {
            let p = m.layers[li].engram_kv.as_ref().expect("an Engram layer's projection");
            anyhow::ensure!(p.ty == GType::F16 && !p.act_fp8, "LUMA_PF_ROWS: an Engram projection of type {:?}", p.ty);
            // SAFETY: rows x cols f16 values, as `up_engram` reads them
            let h: &[half::f16] = unsafe { std::slice::from_raw_parts(p.bytes().as_ptr().cast(), p.rows * p.cols) };
            let Some((q, sc)) = crate::numerics::f16_to_fp8b32(h, p.rows, p.cols) else { bail!("LUMA_PF_ROWS: {} is not exactly FP8", p.name) };
            proj_at.push((at, q.len(), std::mem::size_of_val(&sc[..])));
            at += q.len().next_multiple_of(512) + std::mem::size_of_val(&sc[..]).next_multiple_of(512);
            blobs.push((q, sc));
        }
        let mut proj = HostBuf::new(at.max(1))?;
        for (&(at, n, ns), (q, sc)) in proj_at.iter().zip(&blobs) {
            let dst = &mut proj.as_mut_slice::<u8>()[at..];
            // SAFETY: plain values as bytes
            let (q, sc) = unsafe { (std::slice::from_raw_parts(q.as_ptr() as *const u8, n), std::slice::from_raw_parts(sc.as_ptr() as *const u8, ns)) };
            dst[..n].copy_from_slice(q);
            dst[n.next_multiple_of(512)..][..ns].copy_from_slice(sc);
        }
        let [ev_made, ev_out, ev_tail] = evs;
        Ok(Cards {
            side,
            tmax,
            ev_made,
            ev_out,
            ev_tail,
            win: HostBuf::new(of * w * hd * 2)?,
            lat: HostBuf::new(tmax * (comp_row_bytes(hd) + c.idx_dim + c.idx_dim / 32 * 4))?,
            state: HostBuf::new(of * 2 * hd * 4)?,
            eng: HostBuf::new(2 * ENG_SLOT)?,
            proj,
            proj_at,
            need: Default::default(),
            host: Default::default(),
            at: gpus.iter().filter(|_| time_cards()).map(|g| (0..c.cand_layer).map(|_| Ok((0..At::N).map(|_| g.timed_event()).collect::<Result<Vec<_>>>()?.try_into().ok().unwrap())).collect::<Result<_>>()).collect::<Result<_>>()?,
            fast: Default::default(),
        })
    }

    /// Card `i` >= 1's memory for its buffers, `Gpu1Prefill`'s too: a chunk uses the one or the other
    pub fn slab(&self, i: usize) -> Buf {
        let b = self.side[i].slab.as_ref().expect("cards 1..");
        Buf::view(b.ptr, b.bytes)
    }

    /// GPU memory of card `c` this holds
    pub fn vram(&self, c: usize) -> usize {
        let s = &self.side[c];
        s.slab.iter().chain(&s.mats).map(|b| b.bytes).sum()
    }
}

/// bytes of a slot of `Cards::eng`
const ENG_SLOT: usize = 24 << 20;

/// Card 1..'s buffers for its share of chunks of up to `rows` rows
fn card_bufs(g: &Gpu, m: &Model, rows: usize, of: usize, score_ctx: usize) -> Result<PrefillBufs> {
    PrefillBufs::by_rows(g, m, rows, (share(rows, of), GRAIN), score_ctx, false)
}

/// `n` values of a pinned buffer from element `at` on, for a copy the caller orders
pub(super) fn pinned<T: Copy>(b: &HostBuf, at: usize, n: usize) -> &mut [T] {
    assert!((at + n) * std::mem::size_of::<T>() <= b.bytes);
    // SAFETY: inside the buffer; the events of a layer keep the copies into and out of a range apart
    unsafe { std::slice::from_raw_parts_mut((b.host_ptr() as *mut T).add(at), n) }
}

impl GpuModel<'_> {
    /// Whether a chunk of `tn` rows runs by rows
    pub(in crate::gpumodel) fn rows_ok(&self, tn: usize) -> bool {
        self.cards.as_ref().is_some_and(|s| tn >= rows_min() && tn <= s.tmax) && self.rows_can()
    }

    /// Whether this prompt's long chunks may: a text prompt, the fused fast paths, the cards loaded
    fn rows_can(&self) -> bool {
        let c = &self.m.cfg;
        self.cards.as_ref().is_some_and(|s| *s.fast.get_or_init(|| self.rows_fast()))
            && self.images.is_empty()
            && self.embed_bf16
            && pf_narrow()
            && self.g1p.is_some()
            && !self.skip_experts
            && self.m.embed.ty == GType::F16
            && !(self.has_ablate() && self.ablate_on)
            && self.ds.as_ref().is_none_or(|d| d.layers.iter().all(|&l| l >= c.cand_layer))
    }

    /// Whether every expert is in memory and of a kind the int8 passes run
    fn rows_fast(&self) -> bool {
        let c = &self.m.cfg;
        let i8 = self.m.layers.iter().flat_map(|l| &l.experts).all(|x| expert_i8(type_id(x.gate.ty), type_id(x.down.ty), c.dim, c.inter));
        let ok = i8 && self.hybrid.as_ref().is_some_and(|h| h.x16) && !self.has_file_experts() && g1_out_bf16() && self.m.engram.as_ref().is_some_and(|t| t.fmt == crate::model::EngramFmt::Fp8);
        if !ok {
            eprintln!("warning: LUMA_PF_ROWS needs EXL3 experts on int8 (LUMA_PF_M1_I8 with 1 in it), all of them on a GPU or in RAM, LUMA_G1_OUT_BF16=1, LUMA_HYBRID and the FP8 Engram tables: off");
        }
        ok
    }

    /// Buffers of card `i` for its share of chunks of `rows` rows that end below position `ctx`. GPU0's hold a chunk too short to
    /// be dealt as well
    pub(in crate::gpumodel) fn rows_pb(&self, i: usize, rows: usize, ctx: usize) -> Result<PrefillBufs> {
        let of = self.n_cards();
        if i > 0 {
            return card_bufs(self.card_gpu(i), self.m, rows, of, ctx);
        }
        PrefillBufs::by_rows(&self.g, self.m, rows, (share(rows, of).max(rows_min()).min(rows), pf_sub(rows)), ctx, true)
    }

    /// whether the cards' buffers hold their share of a chunk of `t` rows that ends below position `ctx`
    pub(in crate::gpumodel) fn rows_fit(&self, t: usize, ctx: usize) -> Result<bool> {
        let Some(s) = self.cards.as_ref().filter(|_| self.rows_can()) else { return Ok(true) };
        if t > s.tmax {
            return Ok(false);
        }
        let known = s.need.borrow().get(&(t, ctx)).copied();
        let need = match known {
            Some(b) => b,
            None => extent(self.card_gpu(1), || self.rows_pb(1, t, ctx))? + STAGE_BYTES,
        };
        s.need.borrow_mut().insert((t, ctx), need);
        self.g.bind();
        Ok(s.side[1..].iter().all(|x| need <= x.slab.as_ref().unwrap().bytes))
    }

    /// card `i` as the dense half's passes use it
    pub(super) fn card_dense<'a>(&'a self, r: &'a Run, i: usize) -> Dense<'a> {
        if i == 0 {
            return self.dense();
        }
        let s = &r.s.side[i];
        Dense { m: self.m, g: self.card_gpu(i), k: &s.k, freqs: s.freqs.as_ref().unwrap(), topk: &s.topk, idx_fp4: None, hb: true }
    }

    /// Layer `li`'s whole matrices on card `i` >= 1 (`rows_mats`)
    fn card_mats(&self, r: &Run, i: usize, li: usize) -> [DMat; 8] {
        let mut at = r.s.side[i].mats.as_ref().unwrap().ptr;
        self.split.as_ref().unwrap().host.as_ref().unwrap().mats[li].each_ref().map(|h| {
            let d = h.at_dev(at);
            at += h.bytes.next_multiple_of(512) as u64;
            d
        })
    }

    fn card_weights<'a>(&'a self, i: usize, li: usize, mats: &'a Option<[DMat; 8]>) -> LayerW<'a> {
        let s = self.card_layer(i, li);
        match mats {
            None => LayerW::from(s),
            Some([q_a, q_b, kv, o_a, o_b, gate, up, down]) => LayerW { s, q_a, q_b, kv, o_a, o_b, gate, up, down },
        }
    }

    /// Copy layer `li`'s matrices to cards 1.. once the layer before is done with theirs
    fn rows_mats(&self, r: &Run, li: usize) -> Result<()> {
        let host = self.split.as_ref().unwrap().host.as_ref().unwrap();
        for i in 1..r.cards() {
            let (g, s) = (self.card_gpu(i), &r.s.side[i]);
            g.bind();
            g.wait_bg(s.ev_mats_free, &s.mat)?;
            let mut at = s.mats.as_ref().unwrap().ptr;
            for h in &host.mats[li] {
                g.htod_bg(&s.mat, at, host.bytes(h))?;
                at += h.bytes.next_multiple_of(512) as u64;
            }
            g.record_bg(s.ev_mats, &s.mat)?;
        }
        self.g.bind();
        Ok(())
    }

    /// The main stream of card `i` waits for the FFN half of the layer before on its rows lo..hi
    fn rows_wait(&self, r: &Run, i: usize, lo: usize, hi: usize) -> Result<()> {
        let g = self.card_gpu(i);
        r.passes[i].iter().zip(&r.s.ev_tail[i]).filter(|(p, _)| p.a < hi && lo < p.a + p.n).try_for_each(|(_, &e)| g.wait(e, false))
    }

    /// LUMA_PROF=cards: card `i` is at point `p` of layer `li`
    pub(super) fn rows_at(&self, r: &Run, i: usize, li: usize, p: At) -> Result<()> {
        let Some(ev) = r.s.at.get(i) else { return Ok(()) };
        let g = self.card_gpu(i);
        if matches!(p, At::Tail) { g.record_bg(ev[li][p as usize], &r.s.side[i].tail) } else { g.record(ev[li][p as usize], false) }
    }

    /// LUMA_PROF=cards: the chunk's times, every card idle
    fn rows_times(&mut self, r: &Run) -> Result<()> {
        const NAMES: [&str; At::N] = ["attention, first batch", "attention, second batch", "shared expert", "wait for the first inputs", "experts, first batch", "wait for the second inputs", "experts, second batch", "sums after the experts", "next layer after the experts"];
        for (i, at) in r.s.at.iter().enumerate() {
            let mut sum = [0f64; At::N];
            for (li, ev) in at.iter().enumerate() {
                let ms = |a: Event, b: Event| self.card_gpu(i).elapsed_ms(a, b).map(|x| x as f64);
                for p in 0..At::N - 1 {
                    sum[p] += ms(ev[p], ev[p + 1])?;
                }
                if let Some(next) = at.get(li + 1) {
                    sum[At::N - 1] += ms(ev[At::Experts1 as usize], next[0])?;
                }
            }
            eprintln!("card {i}, ms: {}", NAMES.iter().zip(sum).map(|(n, t)| format!("{n} {t:.0}")).collect::<Vec<_>>().join("; "));
        }
        if time_cards() {
            let mut h = r.s.host.borrow_mut();
            eprintln!("host, ms: {}", h.0.iter().map(|(n, t)| format!("{n} {t:.0}")).collect::<Vec<_>>().join("; "));
            *h = Default::default();
        }
        self.g.bind();
        Ok(())
    }

    /// `prof`: every card idle, the time since `t` under `what`
    pub(super) fn rows_mark(&mut self, r: &Run, t: &mut std::time::Instant, what: &'static str) -> Result<()> {
        if self.prof.is_some() && !time_cards() {
            for i in 0..r.cards() {
                self.card_gpu(i).sync_all()?;
            }
            self.g.bind();
            *self.prof.as_mut().unwrap().entry(what).or_default() += t.elapsed().as_secs_f64();
            *t = std::time::Instant::now();
        }
        Ok(())
    }

    /// The chunk `tokens` from self.pos on through the layers below `cand_layer`, its rows dealt over the cards, and what
    /// later tokens read of layer `cand_layer`; with `last` GPU0 then has the streams of the prompt's last rows, the decoder
    /// cone, at the head of `pb`: gives their number
    pub(super) fn prefill_rows(&mut self, pb: &PrefillBufs, tokens: &[u32], last: bool, hybrid: &mut Option<&mut Hybrid>, erows: &mut Option<EngramRows>, report: &mut dyn FnMut(usize)) -> Result<usize> {
        let s = self.cards.take().expect("rows_ok");
        let r = self.prefill_rows_with(&s, pb, tokens, last, hybrid, erows, report);
        if r.is_err() {
            // (the caller drains the streams before anything of this is used again)
            for i in 0..s.side.len() {
                let _ = self.card_gpu(i).sync_all();
            }
            self.g.bind();
        }
        self.cards = Some(s);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_rows_with(&mut self, s: &Cards, pb: &PrefillBufs, tokens: &[u32], last: bool, hybrid: &mut Option<&mut Hybrid>, erows: &mut Option<EngramRows>, report: &mut dyn FnMut(usize)) -> Result<usize> {
        let m = self.m;
        let c = &m.cfg;
        let (tn, p0, of) = (tokens.len(), self.pos, self.n_cards());
        let cuts = cuts(tn, of);
        let ctx = self.score_ctx(p0 + tn);
        anyhow::ensure!(pb.all.is_some() && pb.chunk >= tn && pb.tmax >= cuts[1] && pb.sub % GRAIN == 0, "prefill by rows: buffers for {} of {} rows", pb.tmax, pb.chunk);
        let slab = self.pb_slab.as_ref().map(|b| (b.ptr, b.bytes as u64)).ok_or_else(|| anyhow::anyhow!("LUMA_PF_ROWS needs LUMA_LEND"))?;
        let rest = |from: u64, end: u64| (from.next_multiple_of(512), end.saturating_sub(from.next_multiple_of(512)) as usize);
        let (mut pbs, mut stage) = (vec![], vec![rest(pb.slab_end, slab.0 + slab.1)]);
        for i in 1..of {
            let (g, slab) = (self.card_gpu(i), s.side[i].slab.as_ref().unwrap());
            let (b, end) = g.with_carve(slab.ptr, slab.bytes, || Ok((self.rows_pb(i, tn, ctx)?, g.alloc(1)?.ptr)))?;
            pbs.push(b);
            stage.push(rest(end, slab.ptr + slab.bytes as u64));
        }
        self.g.bind();
        let (passes, size) = passes(&cuts);
        let r = Run { s, pb: pbs, stage, cuts, passes, size, p0, tn };
        self.route_host_for(pb, tn * c.top_k)?;
        let mut t = std::time::Instant::now();
        self.rows_inputs(&r, pb, tokens)?;
        self.rows_mats(&r, 0)?;
        r.host("inputs");
        self.rows_mark(&r, &mut t, "rows: inputs")?;
        r.host("inputs");
        let cone = if last { tn.min(self.cone()) } else { 0 };
        for li in 0..c.cand_layer {
            report(li);
            if self.progress.is_some() {
                note_prefill_layer(p0, tn, li);
            }
            if let Some(e) = c.engram_layers.iter().position(|&x| x == li) {
                let tq = std::time::Instant::now();
                let rows = erows.as_ref().ok_or_else(|| anyhow::anyhow!("engram rows: no gather job"))?.rx.recv().map_err(|_| anyhow::anyhow!("engram gather thread ended early (layer {li})"))??;
                self.ptimes.engram_wait += tq.elapsed();
                self.rows_mark(&r, &mut t, "rows: Engram rows wait")?;
                r.host("wait for the Engram rows");
                self.rows_engram(&r, pb, li, e, &rows)?;
                r.host("Engram");
                self.rows_mark(&r, &mut t, "rows: Engram")?;
            }
            let src = m.layers[li].ratio > 0 && c.kv_sources.contains(&li);
            let aw = if src { self.rows_kv(&r, pb, li, tn, true)? } else { self.rows_w16(&r, pb, li)? };
            self.rows_mark(&r, &mut t, "rows: matrices, compressed rows")?;
            self.rows_attention(&r, pb, li, &aw, src)?;
            self.rows_mats(&r, li + 1)?;
            self.rows_mark(&r, &mut t, "rows: attention, router, shared expert")?;
            let tq = std::time::Instant::now();
            self.rows_moe(&r, pb, li, hybrid.as_deref_mut().expect("rows_ok"), last, &mut t)?;
            let dt = tq.elapsed();
            self.ptimes.moe_total += dt;
            if dt > self.ptimes.moe_max {
                (self.ptimes.moe_max, self.ptimes.moe_max_layer) = (dt, li);
            }
        }
        report(c.cand_layer);
        self.rows_kv(&r, pb, c.cand_layer, tn - cone, false)?;
        if cone > 0 {
            self.rows_cone(&r, pb, tn - cone)?;
        }
        for i in 0..of {
            self.card_gpu(i).sync_all()?;
        }
        self.g.bind();
        self.rows_times(&r)?;
        self.rows_mark(&r, &mut t, "rows: layer 20's keys and values, the cone to GPU0")?;
        Ok(cone)
    }

    /// The rows' embeddings into the streams, their tables
    fn rows_inputs(&self, r: &Run, pb: &PrefillBufs, tokens: &[u32]) -> Result<()> {
        let c = &self.m.cfg;
        let (d, hc, w) = (c.dim, c.hc, c.window);
        let cin = self.chunk_in.as_ref().expect("a chunk's pinned inputs");
        // a quarter of the pinned rows for each card: each distinct token's row as it is stored, then the card's index
        let part = cin.emb.bytes / r.cards() / 4096 * 4096;
        let mut at = vec![0i32; self.m.embed.rows];
        for i in 0..r.cards() {
            let (g, dn, b) = (self.card_gpu(i), self.card_dense(r, i), r.pb(pb, i));
            let (lo, hi) = (r.cuts[i], r.cuts[i + 1]);
            let n = hi - lo;
            g.bind();
            let mut ids = tokens[lo..hi].to_vec();
            ids.sort_unstable();
            ids.dedup();
            ids.iter().enumerate().for_each(|(j, &t)| at[t as usize] = j as i32);
            let dst = b.a.ptr;
            let idx: &mut [i32] = pinned(&cin.emb, i * part / 4, n);
            idx.iter_mut().zip(&tokens[lo..hi]).for_each(|(o, &t)| *o = at[t as usize]);
            g.htod(dst, idx)?;
            let (row, rows_at) = (d * 2, i * part + (n * 4).next_multiple_of(4096));
            let slice = (part - (n * 4).next_multiple_of(4096)) / row;
            for (j, ids) in ids.chunks(slice).enumerate() {
                if j > 0 {
                    g.sync()?;
                }
                let rows: &mut [u8] = pinned(&cin.emb, rows_at, ids.len() * row);
                let per = ids.len().div_ceil(16).max(64);
                let parts: Vec<_> = rows.chunks_mut(per * row).map(std::sync::Mutex::new).collect();
                reader_pool().run(&|x: &crate::cpu::pool::Ctx| {
                    for ci in (x.id..parts.len()).step_by(x.n) {
                        parts[ci].lock().unwrap().chunks_mut(row).zip(&ids[ci * per..]).for_each(|(o, &t)| o.copy_from_slice(self.m.embed.row(t as usize)));
                    }
                });
                g.htod(dst + (n * 4 + j * slice * row) as u64, pinned::<u8>(&cin.emb, rows_at, ids.len() * row))?;
            }
            g.launch(dn.k["embed_gather_hb"], ((d as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(dst + (n * 4) as u64), Arg::P(dst), Arg::P(b.h.ptr), Arg::I(d as i32), Arg::I(hc as i32)])?;
            self.card_tables(&dn, b, b.mix_f.ptr, r.p0 + lo, n, w)?;
            // nothing to wait for in the first layer
            let s = &r.s.side[i];
            g.record(s.ev_mats_free, false)?;
            g.record(s.ev_staged, false)?;
            r.s.ev_tail[i].iter().chain(&s.ev_free).try_for_each(|&e| g.record(e, false))?;
        }
        // the pinned rows are the next chunk's once every card has them
        for i in 0..r.cards() {
            self.card_gpu(i).sync()?;
        }
        self.g.bind();
        Ok(())
    }

    fn card_tables(&self, dn: &Dense, pb: &PrefillBufs, mix: u64, p0: usize, n: usize, w: usize) -> Result<()> {
        dn.g.launch(dn.k["prefill_tables"], (((n * w.max(24)) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.pos.ptr), Arg::P(pb.winidx.ptr), Arg::P(mix), Arg::I(p0 as i32), Arg::I(n as i32), Arg::I(w as i32)])
    }

    /// The Engram rows of layer `li` into every card's streams
    fn rows_engram(&self, r: &Run, pb: &PrefillBufs, li: usize, e: usize, data: &EngramData) -> Result<()> {
        let c = &self.m.cfg;
        let (hd, per, of) = (c.engram_dim, (c.engram_ngram - 1) * c.engram_heads, r.cards());
        let w = per * hd;
        let EngramData::CompactBf16 { idx, ubuf } = data else { bail!("LUMA_PF_ROWS needs LUMA_PF_ENGRAM_RING and LUMA_PF_ENGRAM_BF16") };
        let whole = self.layers[li].engram_kv.as_ref().unwrap();
        let (at, nq, ns) = r.s.proj_at[e];
        let own = |i: usize| (r.cuts[i], r.cuts[i + 1] - r.cuts[i]);
        // the attention's q and o, side by side, hold the projection as it is stored, then the rows
        let room = |b: &PrefillBufs| (b.q.ptr, (b.o.ptr + b.o.bytes as u64 - b.q.ptr) as usize);
        for i in 0..of {
            let (g, dn, b) = (self.card_gpu(i), self.card_dense(r, i), r.pb(pb, i));
            g.bind();
            self.rows_wait(r, i, 0, own(i).1)?;
            if i == 0 {
                dn.dequant_dmat_f16(whole, 0, b.w16.ptr)?;
                continue;
            }
            let (q, n) = room(b);
            let sc = q + nq.next_multiple_of(512) as u64;
            anyhow::ensure!(nq.next_multiple_of(512) + ns <= n, "prefill by rows: the Engram projection does not fit");
            g.htod(q, pinned::<u8>(&r.s.proj, at, nq))?;
            g.htod(sc, pinned::<u8>(&r.s.proj, at + nq.next_multiple_of(512), ns))?;
            let m = DMat { buf: Buf::view(q, nq), scale: Some(Buf::view(sc, ns)), ty: GType::Fp8B32, rows: whole.rows, cols: whole.cols, act_fp8: false, q8r: false, q6: None, m1: None };
            dn.dequant_dmat_f16(&m, 0, b.w16.ptr)?;
        }
        // the distinct rows and each card's index of them, put in place there; or, too many, in place already a pass at a time
        let row_bytes = ubuf.len() * 2;
        let gather = hd % 8 == 0 && (0..of).all(|i| row_bytes + own(i).1 * per * 4 <= room(r.pb(pb, i)).1);
        let slot = |n: usize, bytes: usize| pinned::<u8>(&r.s.eng, (n % 2) * ENG_SLOT, bytes);
        let ready = |n: usize| (0..of).try_for_each(|i| self.card_gpu(i).event_sync(r.s.side[i].ev_eng[n % 2]));
        let mut n = 0;
        if gather {
            // SAFETY: plain values as bytes
            let bytes = |p: *const u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) };
            let mut send = |src: &[u8], to: &dyn Fn(usize) -> Option<u64>| -> Result<()> {
                for (j, part) in src.chunks(ENG_SLOT).enumerate() {
                    if n >= 2 {
                        ready(n)?;
                    }
                    let dst = slot(n, part.len());
                    let per_thr = part.len().div_ceil(pin_threads()).next_multiple_of(4096);
                    let parts: Vec<std::sync::Mutex<(&mut [u8], &[u8])>> = dst.chunks_mut(per_thr).zip(part.chunks(per_thr)).map(std::sync::Mutex::new).collect();
                    reader_pool().run(&|x: &crate::cpu::pool::Ctx| {
                        for ci in (x.id..parts.len()).step_by(x.n) {
                            let mut p = parts[ci].lock().unwrap();
                            let (o, s) = &mut *p;
                            o.copy_from_slice(s);
                        }
                    });
                    for i in 0..of {
                        let g = self.card_gpu(i);
                        g.bind();
                        if let Some(at) = to(i) {
                            g.htod(at + (j * ENG_SLOT) as u64, slot(n, part.len()))?;
                        }
                        g.record(r.s.side[i].ev_eng[n % 2], false)?;
                    }
                    n += 1;
                }
                Ok(())
            };
            send(bytes(ubuf.as_ptr() as *const u8, row_bytes), &|i| Some(room(r.pb(pb, i)).0))?;
            for i in 0..of {
                let (lo, len) = own(i);
                let part = &idx[lo * per..(lo + len) * per];
                send(bytes(part.as_ptr() as *const u8, part.len() * 4), &|j| (j == i).then(|| room(r.pb(pb, i)).0 + row_bytes as u64))?;
            }
        }
        for a0 in (0..own(of - 1).1.max(own(0).1).max(own(of / 2).1)).step_by(GRAIN) {
            for i in 0..of {
                let (lo, len) = own(i);
                if a0 >= len {
                    continue;
                }
                let na = GRAIN.min(len - a0);
                let (g, dn, b) = (self.card_gpu(i), self.card_dense(r, i), r.pb(pb, i));
                g.bind();
                if gather {
                    let u = room(b).0;
                    g.launch(dn.k["engram_gather"], (((w / 8) as u32).div_ceil(256), na as u32, 1), 256, 0, &[Arg::P(u), Arg::P(u + (row_bytes + a0 * per * 4) as u64), Arg::P(b.act16.ptr), Arg::I(per as i32), Arg::I(hd as i32)])?;
                } else {
                    if n >= 2 {
                        ready(n)?;
                    }
                    let rows: &mut [u16] = pinned(&r.s.eng, (n % 2) * ENG_SLOT / 2, na * w);
                    expand_engram_slice(&idx[(lo + a0) * per..(lo + a0 + na) * per], ubuf, hd, rows);
                    g.htod(b.o.ptr, rows)?;
                    g.record(r.s.side[i].ev_eng[n % 2], false)?;
                    n += 1;
                    dn.dequant16(GType::BF16 as u32 as i32, b.o.ptr, 0, b.act16.ptr, na, w)?;
                }
                let qk = self.card_layer(i, li).engram_qk.as_ref().unwrap().ptr;
                let gate = if pf_engram_fp16_acc() {
                    g.gemm_f16h_c16(b.act16.ptr, b.w16.ptr, b.tmp.ptr, na, whole.cols, whole.rows, whole.rows)?;
                    "engram_gate_t_f16_hb"
                } else {
                    g.gemm_f16(b.act16.ptr, b.w16.ptr, b.tmp.ptr, na, whole.cols, whole.rows, whole.rows)?;
                    "engram_gate_t_hb"
                };
                g.launch(dn.k[gate], (c.hc as u32, na as u32, 1), 1024, 0, &[Arg::P(dn.h_row(b, a0)), Arg::P(b.tmp.ptr), Arg::P(qk), Arg::I(c.dim as i32), Arg::F(c.eps)])?;
            }
        }
        // the pinned slots are the next Engram layer's
        ready(0)?;
        ready(1)?;
        self.g.bind();
        Ok(())
    }

    /// Each card's matrices of layer `li` dequantized for the attention
    fn rows_w16(&self, r: &Run, pb: &PrefillBufs, li: usize) -> Result<Vec<Option<AttnW16>>> {
        let aws = (0..r.cards())
            .map(|i| {
                let mats = (i > 0).then(|| self.card_mats(r, i, li));
                self.card_w16(r, pb, i, &self.card_weights(i, li, &mats), li, true)
            })
            .collect();
        self.g.bind();
        aws
    }

    /// card `i`'s, once its matrices are there; `full`: more than what the caches take
    fn card_w16(&self, r: &Run, pb: &PrefillBufs, i: usize, l: &LayerW, li: usize, full: bool) -> Result<Option<AttnW16>> {
        let (g, dn) = (self.card_gpu(i), self.card_dense(r, i));
        g.bind();
        g.wait(r.s.side[i].ev_mats, false)?;
        let aw = dn.build_attn_w16(r.pb(pb, i), l, li, if full { 0 } else { 1 }, 1)?;
        anyhow::ensure!(aw.is_some(), "prefill by rows: layer {li}'s matrices do not fit w16");
        Ok(aw)
    }

    /// A `kv_sources` layer's first round: the chunk rows below `end`'s window KV, latents and index keys, into every card's
    /// caches. `more`: the second one follows (`rows_attention`), which reads the cards' own rows in `wins` and takes in the
    /// later cards' caches. Gives each card's dequantized matrices, for both
    fn rows_kv(&mut self, r: &Run, pb: &PrefillBufs, li: usize, end: usize, more: bool) -> Result<Vec<Option<AttnW16>>> {
        let m = self.m;
        let c = &m.cfg;
        let (d, hd, w, ratio) = (c.dim, c.head_dim, c.window, m.layers[li].ratio);
        let (compressed, src, idx) = (ratio > 0, ratio > 0 && c.kv_sources.contains(&li), c.index_sources.contains(&li));
        let of = r.cards();
        let mut aws = vec![];
        for i in 0..of {
            let (lo, hi) = r.below(i, end);
            let n = hi - lo;
            if n == 0 {
                aws.push(None);
                continue;
            }
            let (g, dn, b, s) = (self.card_gpu(i), self.card_dense(r, i), r.pb(pb, i), &r.s.side[i]);
            let mats = (i > 0).then(|| self.card_mats(r, i, li));
            let l = self.card_weights(i, li, &mats);
            let kv = l.s.kv_ptrs();
            let aw = self.card_w16(r, pb, i, &l, li, more)?;
            if src && i > 0 && (r.p0 + lo) % 2 == 1 && ratio == 2 {
                // the pair the card before began
                g.wait(r.s.side[i - 1].ev_shared, false)?;
                g.htod(kv.state.0, pinned::<f32>(&r.s.state, (i - 1) * 2 * hd, hd))?;
                g.htod(kv.state.1, pinned::<f32>(&r.s.state, (i - 1) * 2 * hd + hd, hd))?;
            }
            for a0 in (0..n).step_by(b.sub) {
                let na = b.sub.min(n - a0);
                self.rows_wait(r, i, a0, a0 + na)?;
                let x = b.attn_x(a0, d);
                self.card_x(&dn, b, &l, a0, na, x)?;
                dn.window_kv(b, &l, x, a0, na, compressed, aw.as_ref())?;
                if src {
                    let p = r.p0 + lo + a0;
                    let lat = dn.latents(b, &l, ratio, kv.state, x, p, na, aw.as_ref())?;
                    if lat.n > 0 {
                        let at = p / ratio;
                        if idx {
                            dn.index_keys(b, &l, &lat, kv.codes + (at * c.idx_dim) as u64, kv.units + (at * c.idx_dim / 32 * 4) as u64, aw.as_ref())?;
                        }
                        dn.comp_store(b, &lat, kv.comp + (at * comp_row_bytes(hd)) as u64)?;
                    }
                }
            }
            // to the other cards
            let nw = n.min(w);
            g.dtoh(pinned::<u16>(&r.s.win, i * w * hd, nw * hd), dn.win_row(b, n - nw))?;
            if src {
                for (dev, at, bytes) in self.lat_parts(r, li, lo, hi, kv) {
                    g.dtoh(pinned::<u8>(&r.s.lat, at, bytes), dev)?;
                }
                if ratio == 2 && (r.p0 + hi) % 2 == 1 {
                    g.dtoh(pinned::<f32>(&r.s.state, i * 2 * hd, hd), kv.state.0)?;
                    g.dtoh(pinned::<f32>(&r.s.state, i * 2 * hd + hd, hd), kv.state.1)?;
                }
            }
            g.record(s.ev_shared, false)?;
            if !more {
                g.record(s.ev_mats_free, false)?;
            }
            aws.push(aw);
        }
        for i in 0..of {
            if !more {
                self.rows_kv_in(r, pb, li, end, i, true)?;
                continue;
            }
            self.card_gpu(i).bind();
            self.rows_ring_in(r, pb, li, i)?;
            self.rows_kv_in(r, pb, li, end, i, false)?;
        }
        self.g.bind();
        if src {
            self.comp_src = li;
            self.layers[li].n_comp = (r.p0 + end) / ratio;
            if idx {
                self.idxk_src = li;
                self.layers[li].n_idx = (r.p0 + end) / ratio;
            }
        }
        Ok(aws)
    }

    /// Card `i` takes in the compressed rows and index keys the cards before it made of layer `li`'s chunk rows below `end`;
    /// with `rest` (its attention done, or none) those of the cards after it as well, the half pair after the last row and
    /// the window ring after it: then its caches are what one pass over the rows leaves
    fn rows_kv_in(&self, r: &Run, pb: &PrefillBufs, li: usize, end: usize, i: usize, rest: bool) -> Result<()> {
        let c = &self.m.cfg;
        let (hd, w, ratio, of) = (c.head_dim, c.window, self.m.layers[li].ratio, r.cards());
        let (g, dn, b, kv) = (self.card_gpu(i), self.card_dense(r, i), r.pb(pb, i), self.card_kv(i, li));
        g.bind();
        if ratio > 0 && c.kv_sources.contains(&li) {
            // (without a second round, layer `cand_layer`'s case, nothing came in before)
            for j in if !rest { 0..i } else if li < c.cand_layer { i + 1..of } else { 0..of } {
                let (lo, hi) = r.below(j, end);
                if j != i && lo < hi {
                    g.wait(r.s.side[j].ev_shared, false)?;
                    for (dev, at, bytes) in self.lat_parts(r, li, lo, hi, kv) {
                        g.htod(dev, pinned::<u8>(&r.s.lat, at, bytes))?;
                    }
                }
            }
            let j = (0..of).rfind(|&j| r.below(j, end).0 < r.below(j, end).1).unwrap_or(i);
            if rest && ratio == 2 && (r.p0 + end) % 2 == 1 && i != j {
                g.htod(kv.state.0, pinned::<f32>(&r.s.state, j * 2 * hd, hd))?;
                g.htod(kv.state.1, pinned::<f32>(&r.s.state, j * 2 * hd + hd, hd))?;
            }
        }
        if !rest {
            return Ok(());
        }
        // the last rows, of as many cards as hold a window of them
        let rows = |j: usize| r.below(j, end).1 - r.below(j, end).0;
        let (mut from, mut have) = (of, 0);
        while from > 0 && have < w {
            from -= 1;
            have += rows(from).min(w);
        }
        for j in from..of {
            let nw = rows(j).min(w);
            if nw > 0 {
                g.wait(r.s.side[j].ev_shared, false)?;
                g.htod(b.kv.ptr, pinned::<u16>(&r.s.win, j * w * hd, nw * hd))?;
                dn.to_ring(b.kv.ptr, kv.window, r.p0 + r.below(j, end).1 - nw, nw)?;
            }
        }
        Ok(())
    }

    /// The compressed rows, key codes and units of chunk rows lo..hi: where they are in `kv`'s caches and in `Cards::lat`, bytes
    fn lat_parts(&self, r: &Run, li: usize, lo: usize, hi: usize, kv: shard::KvPtrs) -> [(u64, usize, usize); 3] {
        let c = &self.m.cfg;
        let ratio = self.m.layers[li].ratio;
        let (g0, g1, b0) = ((r.p0 + lo) / ratio, (r.p0 + hi) / ratio, r.p0 / ratio);
        let (rc, rk, ru) = (comp_row_bytes(c.head_dim), c.idx_dim, c.idx_dim / 32 * 4);
        let part = |dev: u64, row: usize, base: usize| (dev + (g0 * row) as u64, base + (g0 - b0) * row, (g1 - g0) * row);
        [part(kv.comp, rc, 0), part(kv.codes, rk, r.s.tmax * rc), part(kv.units, ru, r.s.tmax * (rc + rk))]
    }

    /// The attention's input of the card's rows a0..a0 + n at `x`
    fn card_x(&self, dn: &Dense, b: &PrefillBufs, l: &LayerW, a0: usize, n: usize, x: u64) -> Result<()> {
        let c = &self.m.cfg;
        dn.g.launch(dn.hk("hc_pre_rms_rows", "hc_pre_rms_rows_hb"), (n as u32, 1, 1), 1024, 0, &[Arg::P(dn.h_row(b, a0)), Arg::P(b.mix_f.ptr + (a0 * 24 * 4) as u64), Arg::P(l.s.attn_norm.ptr), Arg::P(x), Arg::I(c.dim as i32), Arg::F(c.eps)])
    }

    /// Every card's rows through layer `li`'s attention, router and shared expert; their FFN inputs to all cards, their picks
    /// to the host. `src`: `rows_kv` has made the window's rows
    fn rows_attention(&self, r: &Run, pb: &PrefillBufs, li: usize, aws: &[Option<AttnW16>], src: bool) -> Result<()> {
        let c = &self.m.cfg;
        let (d, hd, w, k, of) = (c.dim, c.head_dim, c.window, c.top_k, r.cards());
        let compressed = self.m.layers[li].ratio > 0;
        let (hs, hw) = self.route_host.as_ref().map(|h| (&h.0, &h.1)).unwrap();
        let mats: Vec<_> = (0..of).map(|i| (i > 0).then(|| self.card_mats(r, i, li))).collect();
        let row4 = |base: u64, a: usize, width: usize| base + (a * width * 4) as u64;
        // a pass of each card in turn, so that none waits for the host's launches on the others
        for (j, i) in (0..r.passes.iter().map(Vec::len).max().unwrap_or(0)).flat_map(|j| (0..of).map(move |i| (j, i))) {
            let Some(&p) = r.passes[i].get(j) else { continue };
            let (g, dn, b, s) = (self.card_gpu(i), self.card_dense(r, i), r.pb(pb, i), &r.s.side[i]);
            let (l, aw, own) = (self.card_weights(i, li, &mats[i]), aws[i].as_ref(), r.cuts[i + 1] - r.cuts[i]);
            g.bind();
            // with the window's rows before the pass, which the card makes too
            let h = if src { 0 } else { w.min(p.a) };
            self.rows_wait(r, i, p.a - h, p.a + p.n)?;
            if j == 0 {
                self.rows_at(r, i, li, At::Start)?;
            }
            dn.hc_mixes_rows(&l.s.hc_attn, dn.h_row(b, p.a), row4(b.mix_a.ptr, p.a, 24), p.n)?;
            let x0 = b.xp.as_ref().unwrap().ptr;
            self.card_x(&dn, b, &l, p.a - h, p.n + h, x0)?;
            let x = row4(x0, h, d);
            if !src {
                dn.window_kv(b, &l, x0, p.a - h, p.n + h, compressed, aw)?;
                if j == 0 {
                    g.dtoh(pinned::<u16>(&r.s.win, i * w * hd, w * hd), dn.win_row(b, own - w))?;
                    g.record(s.ev_shared, false)?;
                }
                if p.a < w && p.a + p.n >= w.min(own) {
                    // the first pass with rows whose window begins before the card's
                    self.rows_ring_in(r, pb, li, i)?;
                }
            }
            let q_bf16 = dn.q_bf16(b, &l, p.n);
            dn.queries(b, &l, x, row4(b.pos.ptr, p.a, 1), p.n, compressed, q_bf16, aw)?;
            if compressed && c.index_sources.contains(&li) {
                let kv = self.card_kv(i, self.idxk_src);
                dn.indexer(b, &l, li, Queries { x, r0: p.a, n: p.n, tn: own, p0: r.p0 + r.cuts[i], keys: (kv.codes, kv.units) }, aw)?;
            }
            let comp = if compressed { self.card_kv(i, self.comp_src).comp } else { 0 };
            let at = Attend { r0: p.a, n: p.n, comp, compressed, q_bf16 };
            dn.attend(b, &l, at)?;
            dn.project(b, &l, at, aw)?;
            g.launch(
                dn.k["attn_tail_fused_xb"],
                (p.n as u32, 1, 1),
                1024,
                0,
                &[Arg::P(dn.h_row(b, p.a)), Arg::P(row4(b.a.ptr, p.a, d)), Arg::P(row4(b.mix_a.ptr, p.a, 24)), Arg::P(0), Arg::P(l.s.ffn_norm.ptr), Arg::P(b.x_row(p.a, d)), Arg::I(d as i32), Arg::F(c.eps)],
            )?;
            // the FFN input out, beside the rest
            let at = r.base(p.b) + p.v;
            g.record(r.s.ev_made[i][j], false)?;
            g.wait_bg(r.s.ev_made[i][j], &s.xout)?;
            g.dtoh_bg(&s.xout, pinned::<u16>(self.rows_x_host(), at * d, p.n * d), b.x_row(p.a, d))?;
            g.record_bg(r.s.ev_out[i][j], &s.xout)?;
            dn.hc_mixes_rows(&l.s.hc_ffn, dn.h_row(b, p.a), row4(b.mix_f.ptr, p.a, 24), p.n)?;
            dn.route(b, &l, b.x_row(p.a, d), p.n, row4(b.sel.ptr, p.a, k), row4(b.wts.ptr, p.a, k), 0)?;
            if r.passes[i].get(j + 1).is_none_or(|q| q.b != p.b) {
                let (a, n, v) = r.mine(i, p.b);
                let at = (r.base(p.b) + v) * k;
                g.dtoh(pinned::<i32>(hs, at, n * k), row4(b.sel.ptr, a, k))?;
                g.dtoh(pinned::<f32>(hw, at, n * k), row4(b.wts.ptr, a, k))?;
                g.record(s.ev_route[p.b], false)?;
                self.rows_at(r, i, li, if p.b == 0 { At::Routed0 } else { At::Routed1 })?;
            }
        }
        for i in 0..of {
            let (g, dn, b, s) = (self.card_gpu(i), self.card_dense(r, i), r.pb(pb, i), &r.s.side[i]);
            let l = self.card_weights(i, li, &mats[i]);
            g.bind();
            anyhow::ensure!(dn.shared_fits(b), "prefill by rows: the shared expert does not fit w16");
            dn.shared_w16(b, &l)?;
            for p in &r.passes[i] {
                dn.shared(b, &l, b.x_row(p.a, d), row4(b.a.ptr, p.a, d), p.n, true)?;
            }
            g.record(s.ev_ffn, false)?;
            g.record(s.ev_mats_free, false)?;
            self.rows_at(r, i, li, At::Shared)?;
            self.rows_kv_in(r, pb, li, r.tn, i, true)?;
            // every row's FFN input, the card's own from where they are
            let all = b.all.as_ref().unwrap();
            for bt in 0..BATCHES {
                g.wait_bg(s.ev_free[bt], &s.xin)?;
                for (o, j) in (0..r.passes.iter().map(Vec::len).max().unwrap_or(0)).flat_map(|j| (0..of).map(move |o| (o, j))) {
                    let Some(p) = r.passes[o].get(j).filter(|p| p.b == bt) else { continue };
                    let at = r.base(bt) + p.v;
                    let dst = all.x.ptr + (at * d * 2) as u64;
                    if o == i {
                        g.wait_bg(r.s.ev_made[i][j], &s.xin)?;
                        g.on_bg(&s.xin, || g.dtod(dst, b.x_row(p.a, d), p.n * d * 2))?;
                    } else {
                        g.wait_bg(r.s.ev_out[o][j], &s.xin)?;
                        g.htod_bg(&s.xin, dst, pinned::<u16>(self.rows_x_host(), at * d, p.n * d))?;
                    }
                }
                g.record_bg(s.ev_x[bt], &s.xin)?;
            }
        }
        self.g.bind();
        Ok(())
    }

    /// The window before card `i`'s rows into the head of its `wins`: the ring as the chunk found it, or the card before's
    /// last rows
    fn rows_ring_in(&self, r: &Run, pb: &PrefillBufs, li: usize, i: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (hd, w) = (c.head_dim, c.window);
        let (g, b) = (self.card_gpu(i), r.pb(pb, i));
        g.dtod(b.wins.ptr, self.card_kv(i, li).window, w * hd * 2)?;
        if i > 0 {
            g.wait(r.s.side[i - 1].ev_shared, false)?;
            g.htod(b.kv.ptr, pinned::<u16>(&r.s.win, (i - 1) * w * hd, w * hd))?;
            self.card_dense(r, i).to_ring(b.kv.ptr, b.wins.ptr, r.p0 + r.cuts[i] - w, w)?;
        }
        Ok(())
    }

    /// the pinned FFN inputs of a chunk, bf16 here, batch after batch
    pub(super) fn rows_x_host(&self) -> &HostBuf {
        &self.g1p.as_ref().expect("rows_ok").x_host
    }

    /// The streams and mixes of the chunk rows from `from` on to the head of GPU0's buffers, with those rows' tables
    fn rows_cone(&self, r: &Run, pb: &PrefillBufs, from: usize) -> Result<()> {
        let c = &self.m.cfg;
        let row = c.hc * c.dim;
        let mixes = 24 * 4;
        // through the FFN inputs' memory, which no layer uses any more: every card is waited for first
        let host = self.rows_x_host();
        let n = r.tn - from;
        for i in 0..r.cards() {
            let g = self.card_gpu(i);
            let (lo, hi) = (r.cuts[i].max(from), r.cuts[i + 1]);
            self.rows_wait(r, i, 0, r.cuts[i + 1] - r.cuts[i])?;
            g.sync_all()?;
            if lo >= hi {
                continue;
            }
            let (dn, b, a) = (self.card_dense(r, i), r.pb(pb, i), lo - r.cuts[i]);
            g.dtoh(pinned::<u16>(host, (lo - from) * row, (hi - lo) * row), dn.h_row(b, a))?;
            g.dtoh(pinned::<u8>(host, n * row * 2 + (lo - from) * mixes, (hi - lo) * mixes), b.mix_f.ptr + (a * mixes) as u64)?;
            g.sync()?;
        }
        self.g.bind();
        self.g.htod(pb.h.ptr, pinned::<u16>(host, 0, n * row))?;
        self.g.htod(pb.mix_f.ptr, pinned::<u8>(host, n * row * 2, n * mixes))?;
        self.card_tables(&self.dense(), pb, pb.tmp.ptr, r.p0 + from, n, c.window)
    }

    /// After GPU0's layers from `cand_layer` on (`cone` rows; the chunk ends at self.pos): their windows and
    /// `cand_layer`'s last compressed rows to the other cards
    pub(super) fn rows_done(&mut self, cone: usize) -> Result<()> {
        let pos = self.pos;
        let split = self.split.as_mut().expect("rows_ok");
        if cone == 0 {
            split.fresh(pos);
            return Ok(());
        }
        // (its windows and states of all layers, and the compressed rows from there on)
        split.stale(pos - cone);
        self.split_sync()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_deal_every_row_once() {
        for of in 2..=4 {
            for tn in [8192, 8193, 9215, 44_000, 61_440] {
                let c = cuts(tn, of);
                assert_eq!((c[0], c[of]), (0, tn));
                for w in c.windows(2) {
                    // a window's rows at least: the next card reads them
                    assert!(w[1] - w[0] >= GRAIN && w[1] - w[0] <= share(tn, of), "{tn} over {of}: {c:?}");
                }
                assert!(c[..of].iter().all(|x| x % GRAIN == 0));
            }
        }
    }
    #[test]
    fn passes_take_every_row_once() {
        for of in 2..=4 {
            for tn in [8192, 8193, 9215, 44_000, 61_440] {
                let c = cuts(tn, of);
                let (all, size) = passes(&c);
                assert!(size.iter().sum::<usize>() == tn && size.iter().all(|&n| n <= batch_rows(tn, of)), "{tn} over {of}: {size:?}");
                let mut row = vec![0; tn];
                let mut place = size.map(|n| vec![0; n]);
                for (card, ps) in all.iter().enumerate() {
                    for p in ps {
                        assert!(p.n > 0 && p.n <= GRAIN);
                        row[c[card] + p.a..][..p.n].iter_mut().for_each(|x| *x += 1);
                        place[p.b][p.v..][..p.n].iter_mut().for_each(|x| *x += 1);
                    }
                    // a pass may use what is before its first row: that is made after it
                    assert!(ps.windows(2).all(|w| w[1].a + w[1].n == w[0].a));
                }
                assert!(row.iter().chain(place.iter().flatten()).all(|&x| x == 1), "{tn} over {of}");
            }
        }
    }
}
