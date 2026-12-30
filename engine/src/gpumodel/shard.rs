//! LUMA_SPLIT: the dense half of decode over all of the model's GPUs ("cards"; card 0 is GPU0, card i expert GPU i - 1).
//!
//! Every card holds the hyper-connection streams and runs every layer: it computes its own heads of the attention, its part
//! of the shared expert and its resident routed experts, writes that partial sum to mapped host memory and adds up all the
//! cards' (`Reduce`). All cards read the same values in the same order, so their streams stay equal bit for bit.
//!
//! What is cut (`Part`): `wq_b` and the gate / up by outputs, `wo_a` by its groups, `wo_b` and the down by inputs. `wq_a`,
//! `wkv`, the compressor, the indexer, the norms, the mixes and the router are whole on every card, and so are the caches
//! (`KvPtrs`): the keys and values have one head, which all query heads read.
//!
//! The caches of cards 1.. are copies of GPU0's, which every other path (prefill, checkpoints, the conversation cache)
//! reads and writes. A split pass writes all of them alike. Whatever else changes GPU0's calls `Shards::stale`; the next
//! split pass then brings the others up to date (`GpuModel::split_sync`). A prefill that has itself left every card's
//! caches as GPU0's calls `Shards::fresh` at its end instead.
use super::rows::{Carry, Cut, Events, Kit, Rows, Run, i};
use super::*;
use crate::experts::GpuExperts;
use crate::gpu::{BgStream, Event, HostBuf};
use crate::server::draft::PASS_T;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// LUMA_SPLIT=1 (read once; default off): see the module
pub(super) fn split_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_SPLIT").is_ok_and(|v| v == "1"));
    *ON
}

/// The EXL3 matrices of a layer, in `HostDense`'s order
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Which {
    QA,
    QB,
    Kv,
    OA,
    OB,
    Gate,
    Up,
    Down,
}

pub(super) const WHICH: [Which; 8] = [Which::QA, Which::QB, Which::Kv, Which::OA, Which::OB, Which::Gate, Which::Up, Which::Down];

impl Which {
    /// by the GGUF name of a layer's matrix
    pub fn of(name: &str) -> Option<Which> {
        let t = name.strip_prefix("blk.")?.split_once('.')?.1;
        ["attn_q_a", "attn_q_b", "attn_kv", "attn_output_a", "attn_output_b", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"].iter().position(|n| t.strip_suffix(".weight") == Some(n)).map(|n| WHICH[n])
    }

    fn mat(self, l: &crate::model::Layer) -> &Mat {
        match self {
            Which::QA => &l.q_a,
            Which::QB => &l.q_b,
            Which::Kv => &l.kv,
            Which::OA => &l.o_a,
            Which::OB => &l.o_b,
            Which::Gate => &l.sh_gate,
            Which::Up => &l.sh_up,
            Which::Down => &l.sh_down,
        }
    }
}

/// What card `card` of `of` computes
#[derive(Clone, Debug)]
pub(super) struct Part {
    pub card: usize,
    pub of: usize,
    /// `wo_a`'s groups
    pub groups: Range<usize>,
    /// attention heads: the groups' own
    pub heads: Range<usize>,
    /// hidden units of the shared expert (multiples of 256, the EXL3 kernels' input groups)
    pub units: Range<usize>,
    /// output rows of the head (multiples of 128)
    pub vocab: Range<usize>,
}

impl Part {
    pub fn new(c: &crate::model::Config, card: usize, of: usize) -> Part {
        let cut = |n: usize, unit: usize| {
            let n = n / unit;
            unit * (n * card / of)..unit * (n * (card + 1) / of)
        };
        let groups = cut(c.o_groups, 1);
        let hg = c.n_heads / c.o_groups;
        Part { card, of, heads: groups.start * hg..groups.end * hg, groups, units: cut(c.inter, 256), vocab: cut(c.vocab, 128) }
    }
}

/// One card's caches of a layer: device addresses in that card's context, 0 where the layer has none. The layouts are
/// `DLayer`'s; a compressed row is `comp_row_bytes(head_dim)`, a key's codes `idx_dim` and its units idx_dim / 32 f32.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct KvPtrs {
    /// bf16 [window][head_dim]: position p in slot p % window
    pub window: u64,
    /// the compressed rows of a `kv_sources` layer
    pub comp: u64,
    pub codes: u64,
    pub units: u64,
    /// a pair compressor's carried half, kv and score, f32 [2][head_dim] each
    pub state: (u64, u64),
}

/// A whole EXL3 matrix (or its batch) in `HostDense`: bytes `at..at + bytes` of the buffer, as `up_m1` uploads them
#[derive(Clone)]
pub(super) struct HostMat {
    pub at: usize,
    pub bytes: usize,
    pub k2: usize,
    pub batch: usize,
    pub k: usize,
    pub n: usize,
    ty: GType,
}

impl HostMat {
    /// the matrix as the GEMV and prefill kernels take it, once its bytes are at `ptr` on some card
    pub fn at_dev(&self, ptr: u64) -> DMat {
        DMat { buf: Buf::view(ptr, self.bytes), scale: None, ty: self.ty, rows: self.n * self.batch, cols: self.k, act_fp8: false, q8r: false, q6: None, m1: Some(M1Dense { k2: self.k2, batch: self.batch, k: self.k, n: self.n }) }
    }
}

/// The dense half's whole EXL3 matrices in pinned memory, for a prefill that copies them to the cards by the chunk
pub(super) struct HostDense {
    pub buf: crate::gpu::HostBuf,
    /// [layer][`Which`]
    pub mats: Vec<[HostMat; 8]>,
}

impl HostDense {
    /// layers 0..`layers`
    pub fn load(m: &Model, st: &crate::safetensors::SafeTensors, layers: usize) -> Result<HostDense> {
        let (mut mats, mut blobs, mut at) = (vec![], vec![], 0usize);
        for l in &m.layers[..layers] {
            let mut row = vec![];
            for w in WHICH {
                let w = w.mat(l);
                let keys = exl3_dense_keys(&w.name).ok_or_else(|| anyhow::anyhow!("{}: no EXL3 matrix", w.name))?;
                let (blob, d) = read_m1(st, &keys, w)?;
                row.push(HostMat { at, bytes: blob.len(), k2: d.k2, batch: d.batch, k: d.k, n: d.n, ty: w.ty });
                at += blob.len().next_multiple_of(512);
                blobs.push(blob);
            }
            mats.push(row.try_into().ok().expect("eight matrices"));
        }
        let mut buf = crate::gpu::HostBuf::new(at.max(1))?;
        let dst = buf.as_mut_slice::<u8>();
        for (h, b) in mats.iter().flat_map(|r: &[HostMat; 8]| r).zip(&blobs) {
            dst[h.at..h.at + h.bytes].copy_from_slice(b);
        }
        Ok(HostDense { buf, mats })
    }

    pub fn bytes(&self, h: &HostMat) -> &[u8] {
        &self.buf.as_slice::<u8>()[h.at..h.at + h.bytes]
    }
}

/// bytes of a 16 x 16 tile at K2 half-bits
fn tile(d: &M1Dense) -> usize {
    16 * d.k2
}

/// Matrix `b` of a batch cut to the outputs `ns` (multiples of 128: the output Hadamard's blocks): the same outputs, bit
/// for bit, as the whole matrix' where both have the same input splits
fn cut_outputs(blob: &[u8], d: &M1Dense, ns: &Range<usize>) -> Vec<u8> {
    let (s, tb, row) = (tile(d), crate::t16::trellis_bytes(d.k2, d.k, d.n), d.n / 16);
    let mut out = vec![];
    for kb in 0..d.k / 16 {
        out.extend_from_slice(&blob[(kb * row + ns.start / 16) * s..(kb * row + ns.end / 16) * s]);
    }
    out.extend_from_slice(&blob[tb..tb + 2 * d.k]);
    out.extend_from_slice(&blob[tb + 2 * d.k + 2 * ns.start..tb + 2 * d.k + 2 * ns.end]);
    out
}

/// A matrix cut to the inputs `ks` (multiples of 256): the parts' outputs add up to the whole matrix'
fn cut_inputs(blob: &[u8], d: &M1Dense, ks: &Range<usize>) -> Vec<u8> {
    let (s, tb, row) = (tile(d), crate::t16::trellis_bytes(d.k2, d.k, d.n), d.n / 16);
    let mut out = blob[ks.start / 16 * row * s..ks.end / 16 * row * s].to_vec();
    out.extend_from_slice(&blob[tb + 2 * ks.start..tb + 2 * ks.end]);
    out.extend_from_slice(&blob[tb + 2 * d.k..tb + 2 * (d.k + d.n)]);
    out
}

/// card `p`'s output rows of the head
fn up_head(g: &Gpu, st: &crate::safetensors::SafeTensors, w: &Mat, p: &Part) -> Result<DMat> {
    let keys = exl3_dense_keys(&w.name).ok_or_else(|| anyhow::anyhow!("{}: no EXL3 matrix", w.name))?;
    let (blob, d) = read_m1(st, &keys, w)?;
    Ok(DMat { buf: g.upload(&cut_outputs(&blob, &d, &p.vocab))?, scale: None, ty: w.ty, rows: p.vocab.len(), cols: d.k, act_fp8: false, q8r: false, q6: None, m1: Some(M1Dense { k2: d.k2, batch: 1, k: d.k, n: p.vocab.len() }) })
}

/// `w`'s part of card `p` on `g`
pub(super) fn up_part(g: &Gpu, st: &crate::safetensors::SafeTensors, c: &crate::model::Config, w: &Mat, which: Which, p: &Part) -> Result<DMat> {
    let keys = exl3_dense_keys(&w.name).ok_or_else(|| anyhow::anyhow!("{}: no EXL3 matrix", w.name))?;
    let (blob, d) = read_m1(st, if which == Which::OA { &keys[p.groups.clone()] } else { &keys[..] }, w)?;
    let (blob, k, n) = match which {
        Which::QA | Which::Kv | Which::OA => (blob, d.k, d.n),
        Which::QB => {
            let ns = p.heads.start * c.head_dim..p.heads.end * c.head_dim;
            (cut_outputs(&blob, &d, &ns), d.k, ns.len())
        }
        Which::Gate | Which::Up => (cut_outputs(&blob, &d, &p.units), d.k, p.units.len()),
        Which::OB => {
            let ks = p.groups.start * c.o_lora..p.groups.end * c.o_lora;
            (cut_inputs(&blob, &d, &ks), ks.len(), d.n)
        }
        Which::Down => (cut_inputs(&blob, &d, &p.units), p.units.len(), d.n),
    };
    Ok(DMat { buf: g.upload(&blob)?, scale: None, ty: w.ty, rows: n * d.batch, cols: k, act_fp8: false, q8r: false, q6: None, m1: Some(M1Dense { k2: d.k2, batch: d.batch, k, n }) })
}

/// the cut matrices of layer `l`
fn up_cut(g: &Gpu, st: &crate::safetensors::SafeTensors, c: &crate::model::Config, l: &crate::model::Layer, p: &Part) -> Result<Cut> {
    let up = |w: Which| up_part(g, st, c, w.mat(l), w, p);
    Ok(Cut { q_b: up(Which::QB)?, o_a: up(Which::OA)?, o_b: up(Which::OB)?, sh_gate: up(Which::Gate)?, sh_up: up(Which::Up)?, sh_down: up(Which::Down)? })
}

/// The exchange in mapped host memory: flags, 64 bytes apart, then the sums [sublayer][card][PASS_T][dim] bf16, then the
/// Engram projections GPU0 makes for all [Engram layer][PASS_T][(hc + 1) dim], then the cards' logits [card][PASS_T][its rows
/// of the head]. A slot is written again only after every card
/// has read it: writing a layer's needs all cards' sums of the sublayer before.
#[derive(Clone, Copy)]
struct Slots {
    dim: usize,
    kvn: usize,
    /// Engram layers
    ne: usize,
    /// most output rows of the head on a card
    vocab: usize,
}

const ATTN: usize = 0;
const MOE: usize = 1;
const HEAD: usize = 2;
const SUMS: usize = 4096;

impl Slots {
    fn flag(&self, sub: usize, card: usize) -> u64 {
        64 * (4 * sub + card) as u64
    }
    fn eng_flag(&self, e: usize) -> u64 {
        (1024 + 64 * e) as u64
    }
    /// values from one card's sums to the next one's
    fn stride(&self) -> usize {
        PASS_T * self.dim
    }
    fn sums(&self, sub: usize, card: usize) -> u64 {
        (SUMS + 2 * (4 * sub + card) * self.stride()) as u64
    }
    fn eng(&self, e: usize) -> usize {
        SUMS + 2 * 8 * self.stride() + 4 * e * PASS_T * self.kvn
    }
    fn logits(&self, card: usize) -> usize {
        self.eng(self.ne) + 4 * card * PASS_T * self.vocab
    }
}

/// LUMA_EVPROF: what a card's main stream does between two events of a layer
const PROF: [&str; PROF_N - 1] = ["attention", "its sum, the others' (wait), tail", "router", "routed experts", "shared expert's rest", "FFN sum, the others' and the CPU's (wait), tail"];
const PROF_N: usize = 7;

/// What a card has besides its weights and row buffers, GPU0 too
struct Side {
    part: Part,
    /// the exchange as this card addresses it
    slots: u64,
    /// the CPU worker's exchange as this card addresses it
    xch: u64,
    /// the router kernel's cards 1.. publish here, to nobody
    nowhere: Option<Buf>,
    /// the shared expert's stream and its fork and join
    sh: (Event, Event, BgStream),
    eng_ev: Vec<Event>,
    head: DMat,
    /// LUMA_EVPROF: timed events [layer][PROF_N]
    prof: Vec<Event>,
    publish: Kernel,
    attn_tail: Kernel,
    moe_tail: Kernel,
}

impl Side {
    fn new(g: &Gpu, m: &Model, st: &crate::safetensors::SafeTensors, part: Part, slots: &HostBuf) -> Result<Side> {
        let c = &m.cfg;
        Ok(Side {
            slots: slots.dev_ptr(g)?,
            xch: 0,
            nowhere: if part.card == 0 { None } else { Some(g.alloc_zeroed(4096)?) },
            sh: (g.event()?, g.event()?, g.hi_stream()?),
            eng_ev: c.engram_layers.iter().map(|_| g.event()).collect::<Result<_>>()?,
            head: up_head(g, st, &m.head, &part)?,
            prof: if std::env::var_os("LUMA_EVPROF").is_some() { (0..c.n_layers * PROF_N).map(|_| g.timed_event()).collect::<Result<_>>()? } else { vec![] },
            publish: g.kernel("split_publish")?,
            attn_tail: g.kernel("split_attn_tail")?,
            moe_tail: g.kernel("split_moe_tail")?,
            part,
        })
    }
}

/// One of the cards 1..: what GPU0 has in `GpuModel`
pub(super) struct Card {
    k: HashMap<&'static str, Kernel>,
    /// `wq_b`, `wo_a`, `wo_b` and the shared expert cut to its part; no Engram projection; the rest whole, and the caches
    pub layers: Vec<DLayer>,
    out_norm: Buf,
    freqs: (Buf, Buf),
    ablate: Vec<[Option<Buf>; 3]>,
    m1s: Vec<(Buf, Buf)>,
    m1r: [(Buf, Buf); 2],
    attn_part: Buf,
    tmp: Buf,
    tmp2: Buf,
    router_cnt: Buf,
    /// the routed experts' sums
    out: Buf,
    rows: Rows,
    topk: crate::topk::TopK,
    ev: Events,
    side: Side,
}

/// the kernels cards 1.. run besides `Side`'s
const CARD_KERNELS: &[&str] = &[
    "hc_part", "hc_reduce_finish", "pass_ring_store", "pass_ring_undo", "hc_pre_rms_rows", "rmsnorm", "rope", "rope_mxfp4_codes", "sparse_attn_tile", "sparse_attn_tile_rows",
    "sparse_attn_merge_rf_rows", "kv_finish_rows", "compress_pool_norm", "rope_store_fp4_e4m3", "idx_k_finish", "scale_bf16", "indexer_score_i8_1", "indexer_score_i8",
    "indexer_score_i8_mask", "m1f_gemv_12", "m1f_gemv_12_ef", "m1f_gemv_12_old", "m1f_gemv_rows_12", "m1f_gemv_rows_12_t2", "m1f_gemv_rows_12_t2_ef", "m1f_gemv_rows_12_t3",
    "m1f_gemv_rows_12_t3_ef", "m1f_gemv_rows_12_t4", "m1f_gemv_rows_12_t4_ef", "gemv_bf16", "gemv_bf16_sk", "gemv_bf16_sk1", "gemv_f16", "gemv_f16_1", "gemv_f16_sk", "gemv_f16_sk1",
    "gemv_f32", "gemv_f32_sk", "gemv_q8r", "gemv_q8r1", "gemv_q8r_sk", "gemv_q8r_sk1", "gemv_q6p", "gemv_q6p1", "gemv_q6p_sk", "gemv_q6p_sk1", "gemv_bf16_router_pub_rows", "swiglu",
    "hc_bcast", "engram_gate_t", "ablate_rows",
];

impl Card {
    #[allow(clippy::too_many_arguments)]
    fn new(g: &Gpu, m: &Model, st: &crate::safetensors::SafeTensors, part: Part, max_ctx: usize, slots: &HostBuf) -> Result<Card> {
        let c = &m.cfg;
        let mut k = HashMap::new();
        for &n in CARD_KERNELS {
            k.insert(n, g.kernel(n)?);
        }
        set_row_smem(g, &k)?;
        let up = Upload::new(g, Some(st), Some(&part), c)?;
        let layers = m.layers.iter().map(|l| up.layer(l, || Caches::new(g, m, l, max_ctx))).collect::<Result<Vec<_>>>()?;
        let count = |n: usize| (0..2).map(|_| Ok((g.alloc(n)?, g.upload(&vec![0u32; M1_CNT])?))).collect::<Result<Vec<_>>>();
        let rings = g.upload(&layers.iter().map(|l: &DLayer| l.window.ptr).collect::<Vec<_>>())?;
        let [score, keep, scratch] = Rows::index_bytes(c, max_ctx);
        let nh = part.heads.len();
        let rows = Rows::new(g, c, &layers, part.groups.clone(), (g.alloc(score)?, g.alloc(keep)?, g.alloc(scratch)?), g.alloc(4 * PASS_T * part.vocab.len())?, (0, c.engram_layers.len()), rings)?;
        Ok(Card {
            out_norm: f32buf(g, &m.out_norm)?,
            freqs: (f32buf(g, &m.ropes.0.freqs)?, f32buf(g, &m.ropes.1.freqs)?),
            ablate: load_ablate(g, c)?,
            m1s: count(M1_PART)?,
            m1r: count(PASS_T * M1_PART)?.try_into().ok().expect("two streams"),
            attn_part: g.alloc(4 * PASS_T * (c.window + c.idx_topk).div_ceil(32) * nh * (c.head_dim + 2))?,
            tmp: g.alloc(1 << 20)?,
            tmp2: g.alloc(1 << 17)?,
            router_cnt: g.alloc_zeroed(4)?,
            out: g.alloc(4 * PASS_T * c.dim)?,
            topk: crate::topk::TopK::new(g)?,
            ev: Events { fork: g.event()?, mix: g.event()?, iq: g.event()?, kv: g.event()? },
            side: Side::new(g, m, st, part, slots)?,
            k,
            layers,
            rows,
        })
    }

    fn seat<'a>(&'a self, m: &'a Model, g: &'a Gpu, exp: &'a GpuExperts, slots: Slots, seq: u32, p0: usize, t: usize, ablate_on: bool) -> Seat<'a> {
        Seat {
            run: Run {
                kit: Kit { g, k: &self.k, c: &m.cfg, m1s: &self.m1s, m1r: Some(&self.m1r), actq: 0 },
                m,
                layers: &self.layers,
                cut: None,
                groups: self.side.part.groups.clone(),
                r: &self.rows,
                attn_part: self.attn_part.ptr,
                tmp2: self.tmp2.ptr,
                freqs: (self.freqs.0.ptr, self.freqs.1.ptr),
                topk: &self.topk,
                ev: self.ev,
                p0,
                t,
            },
            side: &self.side,
            slots,
            exp,
            ablate: if ablate_on { &self.ablate } else { &[] },
            tmp: self.tmp.ptr,
            out: self.out.ptr,
            router_cnt: self.router_cnt.ptr,
            out_norm: self.out_norm.ptr,
            lane: false,
            seq,
        }
    }
}

/// Points of a layer where GPU0 does more than the other cards
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum At {
    /// before the layer
    Start,
    /// the picks are out (at `tmp2`), the experts not yet launched
    Routed,
    /// everything but the tail that waits for the others is launched
    Waiting,
}

/// One card in one pass
struct Seat<'a> {
    run: Run<'a>,
    side: &'a Side,
    slots: Slots,
    exp: &'a GpuExperts,
    ablate: &'a [[Option<Buf>; 3]],
    tmp: u64,
    out: u64,
    router_cnt: u64,
    out_norm: u64,
    /// GPU0 computes a part of the CPU's experts (LUMA_LANE): told to the CPU with the picks
    lane: bool,
    /// the sequence number before layer 0's
    seq: u32,
}

impl Seat<'_> {
    fn vector(&self, li: usize, site: usize) -> u64 {
        self.ablate.get(li).and_then(|s| s[site].as_ref()).map_or(0, |b| b.ptr)
    }

    /// The rows' embeddings `emb` [t][dim], first mixes and window table, from pinned memory
    fn inputs(&self, emb: &[f32], mix: &[f32], tab: &[i32]) -> Result<()> {
        let (Kit { g, k, c, .. }, p) = (self.run.kit, self.run.r);
        g.htod(p.tab.ptr, tab)?;
        g.htod(p.x.ptr, emb)?;
        g.launch(k["hc_bcast"], ((c.dim as u32).div_ceil(256), self.run.t as u32, 1), 256, 0, &[Arg::P(p.x.ptr), Arg::P(p.h.ptr), i(c.dim), i(c.hc)])?;
        g.htod(p.mix_f.ptr, mix)
    }

    /// this card's sum of sublayer `sub` (`a`, `b`) to the others
    fn publish(&self, sub: usize, a: u64, b: u64, seq: u32) -> Result<()> {
        let (s, base, card) = (self.slots, self.side.slots, self.side.part.card);
        self.run.kit.g.launch(self.side.publish, (1, 1, 1), 512, 0, &[Arg::P(base + s.sums(sub, card)), Arg::P(a), Arg::P(b), i(self.run.t * s.dim), Arg::P(base + s.flag(sub, card)), Arg::I(seq as i32)])
    }

    /// Engram layer `e`'s projections, which GPU0 made for all, into the streams (its host copy is `slots`)
    fn engram(&self, li: usize, e: usize, host: &HostBuf) -> Result<()> {
        let (Kit { g, k, c, .. }, p, t) = (self.run.kit, self.run.r, self.run.t);
        let (kvn, seq) = (self.slots.kvn, self.seq + li as u32 + 1);
        let kv = p.eng_kv.ptr + (e * PASS_T * kvn * 4) as u64;
        if self.side.part.card > 0 {
            g.wait_value_side(self.side.slots + self.slots.eng_flag(e), seq)?;
            // SAFETY: GPU0 filled it before it raised the flag, and fills it again only once this card is past this layer
            g.htod_side(kv, unsafe { std::slice::from_raw_parts(host.host_ptr().add(self.slots.eng(e)) as *const f32, t * kvn) })?;
            g.record(self.side.eng_ev[e], true)?;
            g.wait(self.side.eng_ev[e], false)?;
        }
        let v = self.vector(li, ABL_ENGRAM);
        if v != 0 {
            g.launch(k["ablate_rows"], (t as u32, 1, 1), 1024, 0, &[Arg::P(kv + (c.hc * c.dim * 4) as u64), Arg::P(v), i(c.dim), i(kvn), Arg::I(0)])?;
        }
        g.launch(k["engram_gate_t"], (c.hc as u32, t as u32, 1), 1024, 0, &[Arg::P(p.h.ptr), Arg::P(kv), Arg::P(self.run.layers[li].engram_qk.as_ref().unwrap().ptr), i(c.dim), Arg::F(c.eps)])
    }

    /// The shared expert's part into `a`, on its own stream beside the routed experts
    fn shared(&self, li: usize) -> Result<()> {
        let (kit, p, t) = (self.run.kit, self.run.r, self.run.t);
        let Kit { g, k, c, .. } = kit;
        let l = &self.run.layers[li];
        let (gate, up, down) = self.run.cut.map_or((&l.sh_gate, &l.sh_up, &l.sh_down), |c| (&c[li].sh_gate, &c[li].sh_up, &c[li].sh_down));
        let n = self.side.part.units.len();
        let (gp, up_, hm) = (self.tmp, self.tmp + (4 * t * n) as u64, self.tmp + (8 * t * n) as u64);
        let (fk, jn, st) = &self.side.sh;
        g.record(*fk, false)?;
        g.wait_bg(*fk, st)?;
        g.on_bg(st, || -> Result<()> {
            kit.shared_gate_up(gate, up, p.x.ptr, gp, up_, t)?;
            g.launch(k["swiglu"], ((n as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(gp), Arg::P(up_), i(n), Arg::P(0), Arg::P(hm), i(n), Arg::F(c.swiglu_limit)])?;
            kit.gemv(down, hm, p.a.ptr, t)
        })?;
        g.record_bg(*jn, st)
    }

    /// Every layer. `emb` ..: `inputs`; `at`: GPU0's further work
    fn layers(&self, (emb, mix, tab): (&[f32], &[f32], &[i32]), host: &HostBuf, at: &mut dyn FnMut(At, usize) -> Result<()>) -> Result<()> {
        let (run, side, s) = (&self.run, self.side, self.slots);
        let Kit { g, k, c, .. } = run.kit;
        let (p, t, d, ne) = (run.r, run.t, c.dim, c.n_experts);
        let (sel, wts) = (run.tmp2, run.tmp2 + 256);
        self.inputs(emb, mix, tab)?;
        let mut carry = Carry { comp_src: usize::MAX, idxk_src: usize::MAX, topk_k: 0 };
        let mut collapsed = false;
        for li in 0..c.n_layers {
            let (l, seq) = (&run.layers[li], self.seq + li as u32 + 1);
            at(At::Start, li)?;
            if let Some(e) = c.engram_layers.iter().position(|&x| x == li).filter(|_| run.m.engram.is_some()) {
                self.engram(li, e, host)?;
            }
            if !collapsed {
                run.attn_input(li)?;
            }
            let ev = |n: usize| if side.prof.is_empty() { Ok(()) } else { g.record(side.prof[li * PROF_N + n], false) };
            ev(0)?;
            run.attention(li, &mut carry)?;
            ev(1)?;
            self.publish(ATTN, p.a.ptr, 0, seq)?;
            let first = side.part.card == 0;
            let hx = if first { side.xch + crate::handoff::X as u64 } else { 0 };
            g.launch(side.attn_tail, (t as u32, 1, 1), 1024, 0, &[Arg::P(side.slots + s.sums(ATTN, 0)), i(s.stride()), Arg::P(side.slots + s.flag(ATTN, 0)), i(side.part.of), Arg::I(seq as i32), Arg::P(p.h.ptr), Arg::P(self.vector(li, ABL_ATTN)), Arg::P(p.mix_a.ptr), Arg::P(l.ffn_norm.ptr), Arg::P(p.x.ptr), Arg::P(hx), i(d), Arg::F(c.eps)])?;
            ev(2)?;
            run.ffn_side(li)?;
            // every card routes for itself; GPU0 tells the CPU
            let to = side.nowhere.as_ref().map_or(side.xch, |b| b.ptr);
            let tword = t as i32 | if self.lane { crate::handoff::NTOK_LANE } else { 0 };
            g.launch(k["gemv_bf16_router_pub_rows"], (ne as u32, 1, 1), 128, 0, &[Arg::P(l.gate_w.buf.ptr), Arg::P(p.x.ptr), Arg::P(self.tmp), Arg::P(l.gate_bias.ptr), Arg::P(sel), Arg::P(wts), i(ne), i(d), i(c.top_k), Arg::F(c.route_scale), Arg::P(0), Arg::P(to), Arg::I(seq as i32), Arg::I(tword), Arg::P(self.router_cnt)])?;
            ev(3)?;
            at(At::Routed, li)?;
            self.shared(li)?;
            self.exp.run_device_fast(g, li, sel, wts, c.top_k, t, p.x.ptr, self.out)?;
            ev(4)?;
            g.wait(side.sh.1, false)?;
            ev(5)?;
            self.publish(MOE, p.a.ptr, self.out, seq)?;
            at(At::Waiting, li)?;
            run.join()?;
            let collapse = li + 1 == c.n_layers || !c.engram_layers.contains(&(li + 1));
            let (nw, round) = if li + 1 < c.n_layers { (run.layers[li + 1].attn_norm.ptr, 1) } else { (self.out_norm, 0) };
            g.launch(side.moe_tail, (t as u32, 1, 1), 1024, 0, &[Arg::P(side.slots + s.sums(MOE, 0)), i(s.stride()), Arg::P(side.slots + s.flag(MOE, 0)), i(side.part.of), Arg::I(seq as i32), Arg::P(side.xch), i(d), Arg::P(p.h.ptr), Arg::P(p.mix_f.ptr), Arg::P(nw), Arg::P(p.x.ptr), Arg::F(c.eps), Arg::I(round), Arg::I(collapse as i32)])?;
            ev(6)?;
            collapsed = collapse;
        }
        Ok(())
    }
}

impl Seat<'_> {
    /// (cards 1..) its rows of the head on x, to GPU0
    fn head(&self, host: &HostBuf) -> Result<()> {
        let (kit, p, t, n, card) = (self.run.kit, self.run.r, self.run.t, self.side.part.vocab.len(), self.side.part.card);
        kit.gemv(&self.side.head, p.x.ptr, p.logits.ptr, t)?;
        // SAFETY: this card's own part of the exchange, which GPU0 has read since the pass before
        kit.g.dtoh(unsafe { std::slice::from_raw_parts_mut(host.host_ptr().add(self.slots.logits(card)) as *mut f32, t * n) }, p.logits.ptr)?;
        kit.g.write_value(self.side.slots + self.slots.flag(HEAD, card), self.seq + kit.c.n_layers as u32)
    }
}

/// A thread a card 1.., which enqueues that card's passes: at about 900 launches a pass each, one thread for all would
/// keep the cards waiting
struct Crew {
    seats: Vec<std::sync::Arc<Post>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

type Job = dyn Fn(usize) + Sync;

#[derive(Default)]
struct Post {
    job: std::sync::Mutex<Option<&'static Job>>,
    /// jobs given, jobs done
    given: AtomicU64,
    done: AtomicU64,
    quit: AtomicBool,
}

impl Crew {
    fn new(n: usize) -> Crew {
        let seats: Vec<std::sync::Arc<Post>> = (0..n).map(|_| Default::default()).collect();
        let threads = seats
            .iter()
            .enumerate()
            .map(|(n, p)| {
                let p = p.clone();
                std::thread::Builder::new()
                    .name(format!("card{}", n + 1))
                    .spawn(move || {
                        // (the spawning thread is pinned to a CPU of its own)
                        crate::cpu::pool::pin_to_set(crate::cpu::pool::aux_cpus());
                        let (mut last, mut idle) = (0, std::time::Instant::now());
                        loop {
                            if p.quit.load(Ordering::Acquire) {
                                return;
                            }
                            if p.given.load(Ordering::Acquire) == last {
                                if idle.elapsed() > std::time::Duration::from_millis(20) {
                                    std::thread::park_timeout(std::time::Duration::from_millis(100));
                                }
                                std::hint::spin_loop();
                                continue;
                            }
                            let job = p.job.lock().unwrap().take();
                            if let Some(job) = job {
                                job(n + 1);
                            }
                            last += 1;
                            p.done.store(last, Ordering::Release);
                            idle = std::time::Instant::now();
                        }
                    })
                    .expect("card thread")
            })
            .collect();
        Crew { seats, threads }
    }

    /// `job(card)` on every thread, beside `own` on this one
    fn run<R>(&self, job: &(dyn Fn(usize) + Sync), own: impl FnOnce() -> R) -> R {
        /// waits for the threads, on unwind too: they use what `job` borrows
        struct Wait<'a>(&'a Crew);
        impl Drop for Wait<'_> {
            fn drop(&mut self) {
                for p in &self.0.seats {
                    while p.done.load(Ordering::Acquire) != p.given.load(Ordering::Acquire) {
                        std::hint::spin_loop();
                    }
                }
            }
        }
        // SAFETY: `Wait` outlasts every use of `job`
        let job: &'static Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static Job>(job) };
        for (p, t) in self.seats.iter().zip(&self.threads) {
            *p.job.lock().unwrap() = Some(job);
            p.given.fetch_add(1, Ordering::Release);
            t.thread().unpark();
        }
        let _wait = Wait(self);
        own()
    }
}

impl Drop for Crew {
    fn drop(&mut self) {
        for (p, t) in self.seats.iter().zip(self.threads.drain(..)) {
            p.quit.store(true, Ordering::Release);
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

pub(super) struct Shards {
    crew: Crew,
    /// cards 1.. (card i works on expert GPU i - 1: `GpuModel::card_gpu`)
    pub cards: Vec<Card>,
    /// GPU0's parts of the cut matrices, a layer each
    cut: Vec<Cut>,
    side: Side,
    at: Slots,
    slots: HostBuf,
    /// pinned staging of `split_sync`
    staging: HostBuf,
    /// the whole matrices in RAM, where a prefill asked for them
    pub host: Option<HostDense>,
    /// the last pass (its first position, its rows) and how many rows of it were kept, for cards 1.. to do so
    kept: Option<(usize, usize, usize)>,
    /// cards 1..'s windows and compressor states equal GPU0's
    fresh: bool,
    /// and their compressed rows and index keys below this position
    rows: usize,
    /// a pass failed: the cards' streams may wait for each other for good
    broken: AtomicBool,
}

impl Shards {
    /// The dense half's parts on GPU0 `g` and the expert GPUs `xgs`, before the experts take their memory
    pub fn load(g: &Gpu, xgs: &[&Gpu], m: &Model, st: &crate::safetensors::SafeTensors, max_ctx: usize) -> Result<Shards> {
        let c = &m.cfg;
        let of = xgs.len() + 1;
        anyhow::ensure!((2..=4).contains(&of), "LUMA_SPLIT: {of} GPUs");
        let at = Slots { dim: c.dim, kvn: (c.hc + 1) * c.dim, ne: c.engram_layers.len(), vocab: (0..of).map(|n| Part::new(c, n, of).vocab.len()).max().unwrap() };
        let mut slots = HostBuf::new(at.logits(of))?;
        slots.as_mut_slice::<u8>().fill(0);
        let cards = std::thread::scope(|s| {
            let hs: Vec<_> = xgs
                .iter()
                .enumerate()
                .map(|(n, g)| {
                    let (g, slots) = (OnThread(*g), &slots);
                    s.spawn(move || {
                        let g = g.get();
                        g.bind();
                        Card::new(g, m, st, Part::new(c, n + 1, of), max_ctx, slots).map(OnThread)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("card load").map(|c| c.0)).collect::<Result<Vec<_>>>()
        })?;
        g.bind();
        let part = Part::new(c, 0, of);
        let cut = m.layers.iter().map(|l| up_cut(g, st, c, l, &part)).collect::<Result<_>>()?;
        Ok(Shards { crew: Crew::new(xgs.len()), cards, cut, side: Side::new(g, m, st, part, &slots)?, at, slots, staging: HostBuf::new(64 << 20)?, host: None, kept: None, fresh: false, rows: 0, broken: AtomicBool::new(false) })
    }

    /// the CPU worker's exchange, once it is there
    pub fn connect(&mut self, xch: &crate::handoff::Xch, gpus: &[&Gpu]) -> Result<()> {
        self.side.xch = xch.buf.dev_ptr(gpus[0])?;
        for (c, g) in self.cards.iter_mut().zip(&gpus[1..]) {
            c.side.xch = xch.buf.dev_ptr(g)?;
        }
        gpus[0].bind();
        Ok(())
    }

    /// GPU0's caches changed from position `from` on (0: any row may have)
    pub fn stale(&mut self, from: usize) {
        self.fresh = false;
        self.kept = None;
        self.rows = self.rows.min(from);
    }

    /// every card's caches hold what GPU0's do, up to position `pos`
    pub fn fresh(&mut self, pos: usize) {
        self.fresh = true;
        self.kept = None;
        self.rows = pos;
    }

    /// let every stream that waits for another card go on, to nothing useful
    fn release(&self) {
        self.broken.store(true, Ordering::Release);
        for f in (0..2048).step_by(64) {
            // SAFETY: inside the flags' part of the buffer
            unsafe { (self.slots.host_ptr().add(f) as *mut u32).write_volatile(u32::MAX) };
        }
    }
}

/// A `Gpu` (or what lives on it) used by one other thread while its owner waits for that thread or uses another GPU
struct OnThread<T>(T);
// SAFETY: see the type; every use is between `Crew::run`'s hand-over and its wait, or in a scope
unsafe impl<T> Send for OnThread<T> {}
unsafe impl<T> Sync for OnThread<T> {}
impl<T: Copy> OnThread<T> {
    fn get(&self) -> T {
        self.0
    }
}

impl DLayer {
    pub(super) fn kv_ptrs(&self) -> KvPtrs {
        let p = |b: &Option<Buf>| b.as_ref().map_or(0, |b| b.ptr);
        let two = |b: &Option<(Buf, Buf)>| b.as_ref().map_or((0, 0), |(a, b)| (a.ptr, b.ptr));
        let (codes, units) = two(&self.idx_codes);
        KvPtrs { window: self.window.ptr, comp: p(&self.comp_cache), codes, units, state: two(&self.comp_state) }
    }
}

impl GpuModel<'_> {
    /// Cards: 1 without LUMA_SPLIT
    pub(super) fn n_cards(&self) -> usize {
        1 + self.split.as_ref().map_or(0, |s| s.cards.len())
    }

    pub(super) fn card_gpu(&self, card: usize) -> &Gpu {
        if card == 0 { &self.g } else { self.xg(card - 1).g }
    }

    /// card `card`'s weights and caches of layer `li` (GPU0's whole matrices for card 0)
    pub(super) fn card_layer(&self, card: usize, li: usize) -> &DLayer {
        if card == 0 { &self.layers[li] } else { &self.split.as_ref().unwrap().cards[card - 1].layers[li] }
    }

    /// card `card`'s caches of layer `li`
    pub(super) fn card_kv(&self, card: usize, li: usize) -> KvPtrs {
        self.card_layer(card, li).kv_ptrs()
    }

    /// `Shards::stale`, where the dense half is split
    pub(super) fn split_stale(&mut self, from: usize) {
        if let Some(s) = self.split.as_mut() {
            s.stale(from);
        }
    }

    /// Cards 1..'s caches as GPU0's again (`Shards::stale`)
    pub(super) fn split_sync(&mut self) -> Result<()> {
        let c = &self.m.cfg;
        let (from, pos, hd) = (self.split.as_ref().unwrap().rows, self.pos, c.head_dim);
        // GPU0's address, the cards' (`KvPtrs`), bytes
        let mut parts: Vec<(u64, fn(&KvPtrs) -> u64, usize, u64, usize)> = vec![];
        for (li, l) in self.m.layers.iter().enumerate() {
            let p = self.card_kv(0, li);
            parts.push((p.window, |p| p.window, li, 0, c.window * hd * 2));
            if p.state.0 != 0 {
                parts.push((p.state.0, |p| p.state.0, li, 0, l.ratio * hd * 4));
                parts.push((p.state.1, |p| p.state.1, li, 0, l.ratio * hd * 4));
            }
            let (r0, r1) = (from / l.ratio.max(1), pos / l.ratio.max(1));
            if p.comp != 0 && r1 > r0 {
                for (at, get, row) in [(p.comp, (|p| p.comp) as fn(&KvPtrs) -> u64, comp_row_bytes(hd)), (p.codes, |p| p.codes, c.idx_dim), (p.units, |p| p.units, c.idx_dim / 32 * 4)] {
                    parts.push((at, get, li, (r0 * row) as u64, (r1 - r0) * row));
                }
            }
        }
        let sp = self.split.as_ref().unwrap();
        let cap = sp.staging.bytes;
        let mut batch: Vec<(u64, fn(&KvPtrs) -> u64, usize, u64, usize, usize)> = vec![];
        let mut used = 0;
        let flush = |batch: &mut Vec<(u64, fn(&KvPtrs) -> u64, usize, u64, usize, usize)>| -> Result<()> {
            // SAFETY: the batch's ranges of the staging buffer are apart and inside it; every copy ends before the next batch
            let at = |o: usize, n: usize| unsafe { std::slice::from_raw_parts_mut(sp.staging.host_ptr().add(o), n) };
            self.g.bind();
            for &(src, _, _, off, n, o) in batch.iter() {
                self.g.dtoh(at(o, n), src + off)?;
            }
            self.g.sync()?;
            for card in 1..=sp.cards.len() {
                let g = self.card_gpu(card);
                g.bind();
                for &(_, get, li, off, n, o) in batch.iter() {
                    g.htod(get(&self.card_kv(card, li)) + off, &*at(o, n))?;
                }
            }
            for card in 1..=sp.cards.len() {
                self.card_gpu(card).bind();
                self.card_gpu(card).sync()?;
            }
            batch.clear();
            Ok(())
        };
        for (src, get, li, off, n) in parts {
            for o in (0..n).step_by(cap / 4) {
                let len = (n - o).min(cap / 4);
                if used + len > cap {
                    flush(&mut batch)?;
                    used = 0;
                }
                batch.push((src, get, li, off + o as u64, len, used));
                used += len.next_multiple_of(64);
            }
        }
        flush(&mut batch)?;
        self.g.bind();
        self.split.as_mut().unwrap().fresh(pos);
        Ok(())
    }

    /// The layers of a pass over all cards: rows `t` of `p`, whose host inputs `emb`, `mix` and `tab` are pinned and set.
    /// Leaves the head's input in GPU0's `p.x`. `engram(e, kv)`: GPU0's projection of Engram layer e's rows to device
    /// address `kv`, on its side stream.
    pub(super) fn split_layers(&mut self, p: &pass::Pass, t: usize, inputs: (&[f32], &[f32], &[i32]), engram: &dyn Fn(&Self, usize, u64) -> Result<()>) -> Result<()> {
        if !self.split.as_ref().unwrap().fresh {
            self.split_sync()?;
        }
        let me: *mut Self = self;
        let sp = self.split.as_ref().unwrap();
        anyhow::ensure!(!sp.broken.load(Ordering::Acquire), "LUMA_SPLIT: an earlier pass failed, the GPUs' streams are lost");
        let (m, slots, seq, p0, on) = (self.m, sp.at, self.seq_base, self.pos, self.ablate_on);
        let kept = sp.kept;
        let gpus: Vec<_> = (0..sp.cards.len()).map(|n| OnThread((self.xg(n).g, self.xg(n).s, &sp.cards[n]))).collect();
        let failed = std::sync::Mutex::new(None);
        let shared = OnThread(sp);
        let fail = |e: anyhow::Error| {
            shared.get().release();
            failed.lock().unwrap().get_or_insert(e);
        };
        let job = |card: usize| {
            let (g, exp, c) = gpus[card - 1].get();
            let r = (|| {
                g.bind();
                if let Some((p0, t, keep)) = kept {
                    c.seat(m, g, exp, slots, seq, p0, t, on).run.keep(keep)?;
                }
                let s = c.seat(m, g, exp, slots, seq, p0, t, on);
                s.layers(inputs, &shared.get().slots, &mut |_, _| Ok(()))?;
                s.head(&shared.get().slots)
            })();
            if let Err(e) = r {
                fail(e.context(format!("GPU{card}")));
            }
        };
        let seat = Seat {
            run: Run { cut: Some(&sp.cut), groups: sp.side.part.groups.clone(), ..self.run(p, t) },
            side: &sp.side,
            slots,
            exp: self.exp0.as_ref().unwrap(),
            ablate: if on { &self.ablate } else { &[] },
            tmp: self.tmp.ptr,
            out: self.out0.ptr,
            router_cnt: self.router_cnt.ptr,
            out_norm: self.out_norm.ptr,
            lane: self.pass_lanes(),
            seq,
        };
        sp.crew.run(&job, || {
            let r = seat.layers(inputs, &sp.slots, &mut |at, li| {
                // SAFETY: what these change (the draft model's state) nothing of `seat` or the other cards' reads
                let gm = unsafe { &mut *me };
                let s = seq + li as u32 + 1;
                match at {
                    At::Start => {
                        gm.ds_feature(li, p.h.ptr, t)?;
                        if let Some(e) = m.cfg.engram_layers.iter().position(|&x| x == li).filter(|_| m.engram.is_some()) {
                            let kv = p.eng_kv.ptr + (e * PASS_T * slots.kvn * 4) as u64;
                            engram(gm, e, kv)?;
                            // SAFETY: every card has read the pass before's
                            let dst = unsafe { std::slice::from_raw_parts_mut(sp.slots.host_ptr().add(slots.eng(e)) as *mut f32, t * slots.kvn) };
                            gm.g.record(gm.eng_ev[e], true)?;
                            gm.g.wait(gm.eng_ev[e], false)?;
                            gm.g.dtoh_side(dst, kv)?;
                            gm.g.write_value_side(sp.side.slots + slots.eng_flag(e), s)?;
                        }
                        Ok(())
                    }
                    At::Routed => gm.pass_routed(p, li, t, s),
                    At::Waiting if li + 1 == m.cfg.n_layers => gm.ds_ahead(t),
                    At::Waiting => Ok(()),
                }
            });
            if let Err(e) = r {
                fail(e);
            }
        });
        let failed = failed.into_inner().unwrap();
        self.split.as_mut().unwrap().kept = None;
        if let Some(e) = failed {
            return Err(e);
        }
        static CHECK: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_SPLIT_CHECK").is_ok_and(|v| v == "1"));
        if *CHECK { self.split_check(p, t) } else { Ok(()) }
    }

    /// LUMA_SPLIT_CHECK=1: after a pass every card has GPU0's streams and caches, bit for bit
    fn split_check(&self, p: &pass::Pass, t: usize) -> Result<()> {
        let (c, sp, pos) = (&self.m.cfg, self.split.as_ref().unwrap(), self.pos + t);
        let read = |card: usize| -> Result<Vec<(String, Vec<u8>)>> {
            let (g, r) = (self.card_gpu(card), if card == 0 { &**p } else { &sp.cards[card - 1].rows });
            g.bind();
            g.sync_all()?;
            let mut v = vec![("streams".to_string(), g.download::<u8>(r.h.ptr, 4 * t * c.hc * c.dim)?), ("head input".to_string(), g.download(r.x.ptr, 4 * t * c.dim)?)];
            for (li, l) in self.m.layers.iter().enumerate() {
                let k = self.card_kv(card, li);
                v.push((format!("layer {li}'s window"), g.download(k.window, 2 * c.window * c.head_dim)?));
                if k.comp != 0 {
                    let n = pos / l.ratio;
                    v.push((format!("layer {li}'s compressed rows"), g.download(k.comp, n * comp_row_bytes(c.head_dim))?));
                    v.push((format!("layer {li}'s index keys"), g.download(k.codes, n * c.idx_dim)?));
                    v.push((format!("layer {li}'s key units"), g.download(k.units, n * c.idx_dim / 32 * 4)?));
                }
            }
            Ok(v)
        };
        let want = read(0)?;
        for card in 1..self.n_cards() {
            for ((what, a), (_, b)) in want.iter().zip(&read(card)?) {
                let n = a.iter().zip(b).filter(|(a, b)| a != b).count();
                if n > 0 {
                    eprintln!("LUMA_SPLIT_CHECK: position {}: {what}: {n} of {} bytes of GPU{card} differ from GPU0's", self.pos, a.len());
                }
            }
        }
        self.g.bind();
        Ok(())
    }

    /// The head on the `t` rows at `x`, all cards' parts of it, into `logits` [t][vocab]
    pub(super) fn head_rows(&self, x: u64, logits: u64, t: usize) -> Result<()> {
        let Some(sp) = self.split.as_ref() else { return self.gemv_t(&self.head, x, logits, t) };
        let (v, h, seq) = (self.m.cfg.vocab, &sp.side.head, self.seq_base + self.m.cfg.n_layers as u32);
        let m1 = h.m1.as_ref().unwrap();
        if t == 1 {
            self.kit().m1_gemv(h, m1, 1, 0, x, 0, logits, false)?;
        } else {
            self.kit().m1_gemv_rows(h.buf.ptr, m1, 1, 0, x, m1.k, 0, logits, v, 0, t, false)?;
        }
        for c in &sp.cards {
            let (part, n) = (&c.side.part, c.side.part.vocab.len());
            self.g.wait_value(sp.side.slots + sp.at.flag(HEAD, part.card), seq)?;
            for j in 0..t {
                // SAFETY: inside the exchange; the card wrote it before it raised the flag
                let row = unsafe { std::slice::from_raw_parts(sp.slots.host_ptr().add(sp.at.logits(part.card) + 4 * j * n) as *const f32, n) };
                self.g.htod(logits + (4 * (j * v + part.vocab.start)) as u64, row)?;
            }
        }
        Ok(())
    }

    /// LUMA_EVPROF: ms a step by card and stage, added to `acc`
    pub(super) fn split_evprof(&self, acc: &mut std::collections::BTreeMap<&'static str, f64>) -> Result<()> {
        static NAMES: std::sync::LazyLock<Vec<String>> = std::sync::LazyLock::new(|| (0..4).flat_map(|c| PROF.iter().enumerate().map(move |(n, w)| format!("gpu{c}: {n} {w}"))).collect());
        let sp = self.split.as_ref().unwrap();
        for card in 0..self.n_cards() {
            let (g, ev) = (self.card_gpu(card), if card == 0 { &sp.side.prof } else { &sp.cards[card - 1].side.prof });
            g.bind();
            g.sync()?;
            for li in 0..self.m.cfg.n_layers {
                for n in 0..PROF_N - 1 {
                    *acc.entry(&NAMES[card * (PROF_N - 1) + n]).or_default() += g.elapsed_ms(ev[li * PROF_N + n], ev[li * PROF_N + n + 1])? as f64;
                }
            }
        }
        self.g.bind();
        Ok(())
    }

    /// Of the last split pass, `t` rows from `p0`, `keep` count: cards 1.. learn it at their next pass
    pub(super) fn split_keep(&mut self, p0: usize, t: usize, keep: usize) {
        if let Some(s) = self.split.as_mut() {
            s.kept = Some((p0, t, keep));
            s.rows = p0 + keep;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// parts of a matrix as `up_part` cuts them multiply as the whole one: outputs bit for bit, inputs as a sum
    #[test]
    fn parts_multiply_as_the_whole() {
        let g = Gpu::new(0).unwrap();
        let (kern, c0) = (g.kernel("m1f_gemv_12").unwrap(), g.upload(&vec![0u32; M1_CNT]).unwrap());
        let part = g.alloc(M1_PART).unwrap();
        let (k, n) = (2048usize, 1024usize);
        let mut seed = 5u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut blob: Vec<u8> = (0..crate::t16::trellis_bytes(12, k, n)).map(|_| rnd() as u8).collect();
        for _ in 0..k + n {
            blob.extend(half::f16::from_f32(if rnd() & 1 == 0 { 0.03 } else { -0.02 }).to_le_bytes());
        }
        let x: Vec<f32> = (0..k).map(|_| (rnd() % 1000) as f32 * 1e-3 - 0.5).collect();
        let d = M1Dense { k2: 12, batch: 1, k, n };
        // `s`: input splits; the same groups of inputs a split in every part
        let mul = |blob: &[u8], x: &[f32], n: usize| -> Vec<f32> {
            let (w, x, y, s) = (g.upload(blob).unwrap(), g.upload(x).unwrap(), g.alloc(4 * n).unwrap(), x.len() / 256);
            g.launch(kern, ((s * n / 128) as u32, 1, 1), 128, 1024, &[Arg::P(w.ptr), Arg::P(blob.len() as u64), Arg::P(0), Arg::P(x.ptr), Arg::I(0), Arg::P(y.ptr), i(x.bytes / 4), i(n), i(s), Arg::P(part.ptr), Arg::P(c0.ptr), Arg::I(0)]).unwrap();
            g.sync().unwrap();
            g.download(y.ptr, n).unwrap()
        };
        let whole = mul(&blob, &x, n);
        let outs: Vec<f32> = [0..384, 384..512, 512..1024].iter().flat_map(|r| mul(&cut_outputs(&blob, &d, r), &x, r.len())).collect();
        assert!(whole.iter().zip(&outs).all(|(a, b)| a.to_bits() == b.to_bits()));
        let parts: Vec<Vec<f32>> = [0..768, 768..1024, 1024..2048].iter().map(|r| mul(&cut_inputs(&blob, &d, r), &x[r.clone()], n)).collect();
        let most = whole.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (j, w) in whole.iter().enumerate() {
            let sum: f32 = parts.iter().map(|p| p[j]).sum();
            assert!((sum - w).abs() < 1e-5 * most, "output {j}: {sum} for {w}");
        }
    }
}
