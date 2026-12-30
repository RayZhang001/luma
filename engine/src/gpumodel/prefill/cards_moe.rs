//! LUMA_PF_ROWS: a layer's routed experts on all cards and the CPU, and the end of its FFN half (cards.rs).
//!
//! With the first batch's picks on the host each expert gets its place for the layer: the card that holds it; for the others
//! the card with the least to do, which has it copied into its stage while the attention is at the second batch; the ones
//! with the fewest rows the CPU. Every card runs its experts on a batch's rows of all cards and sends the sums of the other
//! cards' rows out; each card adds up what arrives for its own.
use super::cards::*;
use super::*;

/// An expert's place
#[derive(Clone, Copy)]
enum Home {
    Cpu,
    /// on card .0, whose `Deal::on` has it at .1
    Card(u8, u16),
}

/// One turn of the CPU's in a batch: experts with their rows (an index of `rows`) and weights; the rows, card after card, as
/// (its place among all, the card's own number); and where a card's begin there
struct Round {
    ex: Vec<(usize, Vec<(usize, f32)>)>,
    rows: Vec<(u32, u32)>,
    at: Vec<usize>,
}

impl Round {
    fn new(r: &Run, b: usize, ex: Vec<(usize, Vec<(u32, f32)>)>) -> Round {
        let base = r.base(b);
        let mut place = vec![usize::MAX; r.size[b]];
        ex.iter().flat_map(|e| &e.1).for_each(|t| place[t.0 as usize] = 0);
        let (mut rows, mut at) = (vec![], vec![0]);
        for i in 0..r.cards() {
            let (a, n, v) = r.mine(i, b);
            for (own, row) in (a..a + n).zip(v..) {
                if place[row] == 0 {
                    place[row] = rows.len();
                    rows.push(((base + row) as u32, own as u32));
                }
            }
            at.push(rows.len());
        }
        Round { ex: ex.into_iter().map(|(e, tk)| (e, tk.into_iter().map(|(row, w)| (place[row as usize], w)).collect())).collect(), rows, at }
    }
}

/// an expert's matrices on a card, as `GpuExperts::slot_ptrs` gives them; the event behind the copy of a staged one
type There = ((u64, u64, u64, i32, i32), Option<crate::gpu::Event>);

struct Deal {
    home: Vec<Home>,
    /// each card's experts, the staged ones last
    on: Vec<Vec<There>>,
}

/// What a card's experts cost it, for the deal: seconds an expert (a layer's dequantizations) and a row, on an RTX 3090
const EXPERT_S: f64 = 0.25e-3;
const ROW_S: f64 = 0.75e-6;
/// and a row of its own in the attention half
const ATTENTION_ROW_S: f64 = 7.6e-6;
/// How far the cards may be through a layer's experts, or a batch's rows of it, when the CPU's sums of the second or of the
/// first batch are done
const CPU_SHARE: [f64; BATCHES] = [0.3, 0.8];

/// One round of batch `b` on the CPU, in its part of `hy`'s buffers: the sums of `rows`, whose FFN inputs are among those of
/// all, `x`
fn cpu_round(hy: &mut Hybrid, b: usize, d: usize, x: &[u16], rows: &[(u32, u32)], ex: &[crate::cpu::moe::ExpertW], toks: &[Vec<(usize, f32)>]) -> std::time::Duration {
    let t = std::time::Instant::now();
    let part = (b * hy.cap / BATCHES) * d..(b * hy.cap / BATCHES + rows.len()) * d;
    let at = &mut hy.x.as_mut_slice::<u16>()[part.clone()];
    for (o, &(row, _)) in at.chunks_mut(d).zip(rows) {
        o.copy_from_slice(&x[row as usize * d..(row as usize + 1) * d]);
    }
    let out = &mut hy.out.as_mut_slice::<f32>()[part.clone()];
    hy.cm.zero_slice(out);
    hy.cm.forward_sparse(ex, d, crate::cpu::moe::Rows::Bf16(&hy.x.as_slice::<u16>()[part]), rows.len(), toks, out, pf_cpu_batch());
    t.elapsed()
}

impl GpuModel<'_> {
    /// Layer `li`'s routed experts for every row and their sums, with the shared expert's, into the streams
    pub(super) fn rows_moe(&mut self, r: &Run, pb: &PrefillBufs, li: usize, hy: &mut Hybrid, last: bool, t: &mut std::time::Instant) -> Result<()> {
        let c = &self.m.cfg;
        let (k, ne) = (c.top_k, c.n_experts);
        // SAFETY: the routing's pinned buffers (route_host_for) of every row's picks, read behind the events of their copies
        let (sel, wts) = {
            let (s, w, _) = self.route_host.as_ref().expect("route_host_for");
            unsafe { (std::slice::from_raw_parts(s.host_ptr() as *const i32, r.tn * k), std::slice::from_raw_parts(w.host_ptr() as *const f32, r.tn * k)) }
        };
        let mut deal = None;
        for b in 0..BATCHES {
            r.host("launches");
            r.s.side.iter().try_for_each(|s| s.ev_route[b].sync())?;
            r.host(["wait for the first picks", "wait for the second picks"][b]);
            if b == 0 {
                let mut cnt = vec![0usize; ne];
                sel[..r.size[0] * k].iter().for_each(|&e| cnt[e as usize] += 1);
                if last && !lend_prefill_counts() {
                    // LUMA_LEND_PREFILL_TAIL: the prompt's last rows, the last card's in the first batch
                    let (_, n, v) = r.mine(r.cards() - 1, 0);
                    let tail = lend_prefill_tail().min(n);
                    sel[(v + n - tail) * k..(v + n) * k].iter().for_each(|&e| self.lend_prompt_pick(li * ne + e as usize));
                }
                deal = Some(self.rows_deal(r, li, &cnt, hy)?);
            }
            r.host("deal");
            let deal = deal.as_ref().unwrap();
            if let Some(n) = self.lend_recent().filter(|n| !n.is_empty() && lend_prefill_counts()) {
                sel[r.base(b) * k..][..r.size[b] * k].iter().for_each(|&e| _ = n[li * ne + e as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed));
            }
            let rounds = self.rows_cpu_rounds(r, b, deal, sel, wts, hy.cap / BATCHES);
            r.host("the CPU's rows");
            if rounds.is_empty() {
                self.rows_experts(r, pb, li, b, deal, sel, wts)?;
            }
            for (n, round) in rounds.iter().enumerate() {
                let (mut done, slot) = (Ok(()), std::sync::Mutex::new((Some(&mut *hy), std::time::Duration::ZERO)));
                let made: Vec<crate::gpu::Event> = r.passes.iter().zip(&r.s.ev_out).flat_map(|(p, e)| p.iter().zip(e).filter(|x| x.0.b == b).map(|x| *x.1)).collect();
                let x = pinned::<u16>(self.rows_x_host(), 0, r.tn * c.dim);
                let (mut ex, mut toks) = (vec![], vec![]);
                for (e, tk) in &round.ex {
                    let (m, [gate, up, down]) = (&self.m.layers[li].experts[*e], self.arena.unwrap().get(li, *e).unwrap());
                    for part in tk.chunks(crate::cpu::moe::MAX_TOKENS) {
                        ex.push(crate::cpu::moe::ExpertW { gu: m.gate.ty, gate, up, dn: m.down.ty, down, tails: crate::cpu::moe::NO_TAILS });
                        toks.push(part.to_vec());
                    }
                }
                let rows = &round.rows;
                let work = |_: &crate::cpu::pool::Ctx| {
                    let mut s = slot.lock().unwrap();
                    if let Some(h) = s.0.take() {
                        // (an error shows in the calls after this)
                        made.iter().for_each(|e| _ = e.sync());
                        s.1 = cpu_round(h, b, c.dim, x, rows, &ex, &toks);
                    }
                };
                // the cards' experts on the batch are launched beside the CPU's
                caller_pool().run_beside(&work, || {
                    if n == 0 {
                        done = self.rows_experts(r, pb, li, b, deal, sel, wts);
                    }
                    r.host("launches of the experts");
                });
                r.host("wait for the CPU");
                let dur = slot.into_inner().unwrap().1;
                self.ptimes.cpu_experts += dur;
                done?;
                if hy.log {
                    eprintln!("rows layer {li}.{b}: CPU {} experts on {} rows {:.1} ms; experts a card, staged {:?}", round.ex.len(), round.rows.len(), dur.as_secs_f64() * 1e3, deal.on.iter().map(|x| (x.len(), x.iter().filter(|x| x.1.is_some()).count())).collect::<Vec<_>>());
                }
                let at = b * hy.cap / BATCHES;
                hy.rows.as_mut_slice::<u32>()[at..].iter_mut().zip(&round.rows).for_each(|(o, row)| *o = row.1);
                if n + 1 < rounds.len() {
                    // its sums before the next round takes their memory
                    for i in 0..r.cards() {
                        let (g, s) = (self.card_gpu(i), &r.s.side[i]);
                        g.wait_bg(s.ev_own[b], &s.tail)?;
                        self.rows_cpu_sums(r, pb, i, b, round, hy)?;
                        g.sync_bg(&s.tail)?;
                    }
                }
            }
            self.rows_mark(r, t, "rows: routed experts")?;
            self.rows_tail(r, pb, li, b, rounds.last(), hy)?;
            self.rows_mark(r, t, "rows: sums")?;
        }
        Ok(())
    }

    /// Each expert's place in layer `li` by the first batch's rows per expert `cnt`; the copies of those staged on their way
    fn rows_deal(&self, r: &Run, li: usize, cnt: &[usize], hy: &Hybrid) -> Result<Deal> {
        let ml = &self.m.layers[li];
        let of = r.cards();
        let scale = r.tn as f64 / r.size[0].max(1) as f64;
        let rows = |e: usize| cnt[e] as f64 * scale;
        let cost = |e: usize| EXPERT_S + rows(e) * ROW_S;
        let (mut home, mut on, mut load) = (vec![Home::Cpu; cnt.len()], vec![vec![]; of], vec![0f64; of]);
        let mut rest = vec![];
        for e in 0..cnt.len() {
            let at = (0..of).find_map(|i| Some((i, if i == 0 { self.exp0.as_ref() } else { Some(self.xg(i - 1).s) }?.slot_ptrs_live(li, e)?)));
            match at {
                Some((i, p)) => {
                    home[e] = Home::Card(i as u8, on[i].len() as u16);
                    on[i].push((p, None));
                    load[i] += cost(e);
                }
                None => rest.push(e),
            }
        }
        rest.sort_unstable_by_key(|&e| cnt[e]);
        let arena = self.arena.expect("rows_fast");
        let bytes = |e: usize| arena.get(li, e).expect("rows_fast").iter().map(|b| b.len()).sum::<usize>().next_multiple_of(256);
        // the fewest rows to the CPU, as long as it is done early enough
        let level = (load.iter().sum::<f64>() + rest.iter().map(|&e| cost(e)).sum::<f64>()) / of as f64;
        // the time of a card's rows of a batch in the attention half: the CPU has the first batch's experts meanwhile, and the
        // links the staged ones
        let ahead = r.tn as f64 / (of * BATCHES) as f64 * ATTENTION_ROW_S;
        let budget = (ahead + level * CPU_SHARE[0]).min(level * CPU_SHARE[1]);
        let mut cpu = 0.0;
        let split = rest.iter().position(|&e| {
            let n = cnt[e] as f64;
            cpu += (n / crate::cpu::moe::MAX_TOKENS as f64).ceil() * bytes(e) as f64 / hy.cpu_bps + n * hy.tok_s;
            cpu > budget
        });
        // a staged expert waits for its copy: what the link carries before the experts begin is free
        let mut used = vec![0usize; of];
        let end = |load: f64, used: usize| load.max(used as f64 / hy.gpu_bps - ahead);
        for &e in rest[split.unwrap_or(rest.len())..].iter().rev() {
            let n = bytes(e);
            let fits = |i: &usize| used[*i] + n <= r.stage[*i].1 && on[*i].iter().filter(|x| x.1.is_some()).count() < r.s.side[*i].ev_stage.len();
            let Some(i) = (0..of).filter(fits)
                .min_by(|&a, &b| end(load[a] + cost(e), used[a] + n).total_cmp(&end(load[b] + cost(e), used[b] + n))) else { continue };
            let (g, s) = (self.card_gpu(i), &r.s.side[i]);
            let j = on[i].iter().filter(|x| x.1.is_some()).count();
            if j == 0 {
                // (the first batch's FFN inputs come first)
                g.wait_bg(s.ev_staged, &s.up)?;
                g.wait_bg(s.ev_x[0], &s.up)?;
            }
            let at = r.stage[i].0 + used[i] as u64;
            let [gate, up, down] = arena.get(li, e).unwrap();
            let (pu, pd) = (at + gate.len() as u64, at + (gate.len() + up.len()) as u64);
            for (p, b) in [(at, gate), (pu, up), (pd, down)] {
                g.htod_bg(&s.up, p, b)?;
            }
            g.record_bg(s.ev_stage[j], &s.up)?;
            home[e] = Home::Card(i as u8, on[i].len() as u16);
            on[i].push(((at, pu, pd, type_id(ml.experts[e].gate.ty), type_id(ml.experts[e].down.ty)), Some(s.ev_stage[j])));
            used[i] += n;
            load[i] += cost(e);
        }
        self.g.bind();
        Ok(Deal { home, on })
    }

    /// Every card's experts on the rows of batch `b`, and the sums on their way
    fn rows_experts(&self, r: &Run, pb: &PrefillBufs, li: usize, b: usize, deal: &Deal, sel: &[i32], wts: &[f32]) -> Result<()> {
        let c = &self.m.cfg;
        let (d, inter, k, of) = (c.dim, c.inter, c.top_k, r.cards());
        let (n, base) = (r.size[b], r.base(b));
        let (sel, wts) = (&sel[base * k..(base + n) * k], &wts[base * k..(base + n) * k]);
        // grouped by card and expert, rows ascending
        let mut cnt: Vec<Vec<usize>> = deal.on.iter().map(|x| vec![0; x.len()]).collect();
        for &e in sel {
            if let Home::Card(i, j) = deal.home[e as usize] {
                cnt[i as usize][j as usize] += 1;
            }
        }
        let mut at: Vec<Vec<usize>> = cnt.iter().map(|x| x.iter().scan(0, |s, &n| Some(std::mem::replace(s, *s + n))).collect()).collect();
        // (a card has the batches' index in their order: at most every pick of the rows before)
        let half = r.s.side[0].idx.bytes / 8;
        let (i0, mut idx): (usize, Vec<(&mut [i32], &mut [f32])>) = (base * k, r.s.side.iter().map(|s| (pinned::<i32>(&s.idx, base * k, n * k), pinned::<f32>(&s.idx, half + base * k, n * k))).collect());
        for (j, (&e, &w)) in sel.iter().zip(wts).enumerate() {
            if let Home::Card(i, x) = deal.home[e as usize] {
                let p = &mut at[i as usize][x as usize];
                (idx[i as usize].0[*p], idx[i as usize].1[*p]) = ((j / k) as i32, w);
                *p += 1;
            }
        }
        for i in 0..of {
            let (g, s, bufs) = (self.card_gpu(i), &r.s.side[i], r.pb(pb, i));
            let (kn, all) = (self.card_dense(r, i).k, bufs.all.as_ref().unwrap());
            let total: usize = cnt[i].iter().sum();
            let (rows, weights) = (all.idx.ptr + (i0 * 4) as u64, all.idx.ptr + all.idx.bytes as u64 / 2 + (i0 * 4) as u64);
            g.bind();
            if total > 0 {
                g.htod(rows, &idx[i].0[..total])?;
                g.htod(weights, &idx[i].1[..total])?;
            }
            g.wait(s.ev_x[b], false)?;
            self.rows_at(r, i, li, if b == 0 { At::Inputs0 } else { At::Inputs1 })?;
            g.memset(all.out, n * d * 4)?;
            if b == 0 {
                // the side stream's part of the scratch is the attention's until here
                s.ev_wfree.iter().try_for_each(|&e| g.record(e, false))?;
            }
            let x = all.x.ptr + (base * d * 2) as u64;
            let e = ExpertI8 { g, k: kn, gather: "gather_t16_pre2_xb_i8", gu: Some((&s.gu, s.ev_gx, s.ev_gu)), act: all.act, gg: all.gg, gup: all.gu, h: all.h16, go: all.go, sub: EXPERT_SUB, d, inter, lim: c.swiglu_limit };
            let (msz, mut off) = ((inter * d) as u64, 0);
            for (turn, (&((wg, wu, wd, gt, dt), staged), &nt)) in deal.on[i].iter().zip(&cnt[i]).filter(|x| *x.1 > 0).enumerate() {
                let (h, w) = (turn % 2, all.w16 + (turn % 2) as u64 * 3 * msz);
                g.wait(s.ev_wfree[h], true)?;
                if let Some(ev) = staged {
                    g.wait(ev, true)?;
                }
                let blocks = 2 * d.div_ceil(512) * (inter / 16) + inter.div_ceil(512) * (d / 16);
                g.launch_side(
                    kn["dequant_m1_i8_3"],
                    (blocks as u32, 1, 1),
                    512,
                    0,
                    &[Arg::I(t16_k2(gt)? as i32), Arg::I(t16_k2(dt)? as i32), Arg::P(wg), Arg::P(wu), Arg::P(wd), Arg::P(w), Arg::P(w + msz), Arg::P(w + 2 * msz), Arg::I(d as i32), Arg::I(inter as i32), Arg::I((gt >= 2000) as i32)],
                )?;
                g.record(s.ev_w[h], true)?;
                g.wait(s.ev_w[h], false)?;
                let tb = (crate::t16::trellis_bytes(t16_k2(gt)?, d, inter) as u64, crate::t16::trellis_bytes(t16_k2(dt)?, inter, d) as u64);
                for s0 in (0..nt).step_by(EXPERT_SUB) {
                    let at = ((off + s0) * 4) as u64;
                    e.pass(x, rows + at, weights + at, all.out, [w, w + msz, w + 2 * msz], [wg, wu, wd], tb, EXPERT_SUB.min(nt - s0))?;
                }
                off += nt;
                g.record(s.ev_wfree[h], false)?;
            }
            // the card's own rows, then the others' over the inputs, as bf16
            let (a, na, v) = r.mine(i, b);
            if na > 0 {
                let nv = na * d;
                g.launch(kn["add_inplace"], ((nv as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(bufs.a.ptr + (a * d * 4) as u64), Arg::P(all.out + (v * d * 4) as u64), Arg::I(nv as i32)])?;
            }
            g.launch(kn["store_bf16"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(all.out), Arg::P(x), Arg::I((n * d) as i32)])?;
            g.record(s.ev_own[b], false)?;
            self.rows_at(r, i, li, if b == 0 { At::Experts0 } else { At::Experts1 })?;
            if b + 1 == BATCHES {
                g.record(s.ev_staged, false)?;
            }
            g.wait_bg(s.ev_own[b], &s.sums)?;
            for (j, o) in (0..r.passes.iter().map(Vec::len).max().unwrap_or(0)).flat_map(|j| (0..of).map(move |o| (j, o))) {
                let Some(p) = r.passes[o].get(j).filter(|p| p.b == b && o != i) else { continue };
                g.dtoh_bg(&s.sums, pinned::<u16>(self.rows_sums(r, i), (base + p.v) * d, p.n * d), x + (p.v * d * 2) as u64)?;
                g.record_bg(s.ev_sum[p.id], &s.sums)?;
            }
            g.record_bg(s.ev_free[b], &s.sums)?;
        }
        self.g.bind();
        Ok(())
    }

    /// card `i`'s sums in pinned memory
    fn rows_sums<'a>(&'a self, r: &'a Run, i: usize) -> &'a crate::gpu::HostBuf {
        r.s.side[i].out.as_ref().unwrap_or_else(|| &self.xg(i - 1).p.unwrap().out_host)
    }

    /// The FFN halves of batch `b`'s rows: all cards' sums and the CPU's (its last round's) on the shared expert's, rounded, into the streams
    fn rows_tail(&self, r: &Run, pb: &PrefillBufs, li: usize, b: usize, cpu: Option<&Round>, hy: &Hybrid) -> Result<()> {
        let (d, of) = (self.m.cfg.dim, r.cards());
        for i in 0..of {
            let (g, dn, bufs, s) = (self.card_gpu(i), self.card_dense(r, i), r.pb(pb, i), &r.s.side[i]);
            let land = bufs.all.as_ref().unwrap().land.ptr;
            g.bind();
            g.wait_bg(s.ev_own[b], &s.tail)?;
            if let Some(round) = cpu {
                self.rows_cpu_sums(r, pb, i, b, round, hy)?;
            }
            for (j, p) in r.passes[i].iter().enumerate().filter(|x| x.1.b == b) {
                let a = bufs.a.ptr + (p.a * d * 4) as u64;
                let nv = p.n * d;
                let from: Vec<usize> = (0..of).filter(|&o| o != i).collect();
                for (n, &o) in from.iter().enumerate() {
                    g.wait_bg(r.s.side[o].ev_sum[p.id], &s.tail)?;
                    g.htod_bg(&s.tail, land, pinned::<u16>(self.rows_sums(r, o), (r.base(p.b) + p.v) * d, nv))?;
                    if n + 1 < from.len() {
                        g.launch_bg(&s.tail, dn.k["add_bf16_inplace"], ((nv as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(land), Arg::I(nv as i32)])?;
                    }
                }
                g.launch_bg(&s.tail, dn.k["moe_tail_fused_bf16_hb"], (p.n as u32, 1, 1), 256, 0, &[Arg::P(dn.h_row(bufs, p.a)), Arg::P(a), Arg::P(land), Arg::P(bufs.mix_f.ptr + (p.a * 24 * 4) as u64), Arg::I(d as i32), Arg::I(1)])?;
                g.record_bg(r.s.ev_tail[i][j], &s.tail)?;
            }
            if b + 1 == BATCHES {
                self.rows_at(r, i, li, At::Tail)?;
            }
        }
        self.g.bind();
        Ok(())
    }

    /// The CPU's experts of batch `b` with their rows there, in as many rounds as `cap` distinct rows a round need: nearly always one
    fn rows_cpu_rounds(&self, r: &Run, b: usize, deal: &Deal, sel: &[i32], wts: &[f32], cap: usize) -> Vec<Round> {
        let k = self.m.cfg.top_k;
        let mut by: std::collections::BTreeMap<usize, Vec<(u32, f32)>> = Default::default();
        let (sel, wts) = (&sel[r.base(b) * k..][..r.size[b] * k], &wts[r.base(b) * k..]);
        for (j, &e) in sel.iter().enumerate() {
            if matches!(deal.home[e as usize], Home::Cpu) && wts[j] != 0.0 {
                by.entry(e as usize).or_default().push(((j / k) as u32, wts[j]));
            }
        }
        let mut rounds: Vec<Vec<(usize, Vec<(u32, f32)>)>> = vec![];
        let (mut mine, mut n) = (vec![false; r.size[b]], cap);
        for (e, tk) in by {
            // (an expert of more rows than fit: in parts)
            for part in tk.chunks(cap) {
                let new = part.iter().filter(|t| !mine[t.0 as usize]).count();
                if n + new > cap {
                    rounds.push(vec![]);
                    mine.fill(false);
                    n = 0;
                }
                n += part.iter().filter(|t| !std::mem::replace(&mut mine[t.0 as usize], true)).count();
                rounds.last_mut().unwrap().push((e, part.to_vec()));
            }
        }
        rounds.into_iter().map(|ex| Round::new(r, b, ex)).collect()
    }

    /// The CPU's sums of card `i`'s rows of batch `b` onto the card's, on its tail stream
    fn rows_cpu_sums(&self, r: &Run, pb: &PrefillBufs, i: usize, b: usize, round: &Round, hy: &Hybrid) -> Result<()> {
        let d = self.m.cfg.dim;
        let (g, bufs, s) = (self.card_gpu(i), r.pb(pb, i), &r.s.side[i]);
        let land = bufs.all.as_ref().unwrap().land.ptr;
        let idx = land + (GRAIN * d * 2) as u64;
        // f32 rows take a landing's place twice
        let at = b * hy.cap / BATCHES;
        for a in (round.at[i]..round.at[i + 1]).step_by(GRAIN / 2) {
            let n = (GRAIN / 2).min(round.at[i + 1] - a);
            let a = at + a;
            g.htod_bg(&s.tail, idx, &hy.rows.as_slice::<u32>()[a..a + n])?;
            g.htod_bg(&s.tail, land, &hy.out.as_slice::<f32>()[a * d..(a + n) * d])?;
            g.launch_bg(&s.tail, self.card_dense(r, i).k["add_rows"], (n as u32, (d as u32).div_ceil(256), 1), 256, 0, &[Arg::P(bufs.a.ptr), Arg::P(land), Arg::P(idx), Arg::I(d as i32)])?;
        }
        Ok(())
    }
}
