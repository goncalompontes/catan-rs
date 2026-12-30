//! What should you do right now? Every legal move is played out many times in worlds that fit
//! everything seen so far, always on the same dice, and clearly worse moves are dropped early.
use crate::board::*;
use crate::game::*;
use crate::live::*;
use crate::mind::*;
use crate::rng::Rng;
use crate::simd::*;
use rayon::prelude::*;
use std::time::Instant;

/// rounds played on after someone else has won
const LATE: usize = 12;

struct Dealt { hand: [Cards; 4], dev: [Cards; 4], bank: Cards, deck: [u8; 25], deck_n: u8 }
pub struct Table<'a> { base: Sim<'a>, deals: Vec<Dealt>, mean: [F8; 4], stage: Stage, cur: usize, first: usize, hero: usize,
    /// how much a near miss counts, next to 1 for a win
    near: f32,
    /// how often you win from here, and games played per second
    pub chance: f64, speed: f64 }

#[derive(Clone, Debug)]
pub struct Choice { pub mv: Move, pub extra: u8, pub plan: usize, pub win: f64, /// behind the best by this much, and its standard error
    pub gap: f64, pub se: f64 }

impl<'a> Table<'a> {
    pub fn new(g: &Game<'a>) -> Table<'a> {
        let np = g.np();
        let deals = g.guesses(2048).into_iter().map(|w| {
            let mut l = g.unseen();
            for q in 0..np { if q != g.hero() { for k in 0..5 { l[k] -= w.dev[q].get(k); } } }
            let (mut deck, mut n) = ([0u8; 25], 0);
            for k in 0..5 { for _ in 0..l[k] { deck[n] = k as u8; n += 1; } }
            Dealt { bank: g.bank(&w.hand), hand: w.hand, dev: w.dev, deck, deck_n: n as u8 }
        }).collect();
        let mut mean = [F8::ZERO; 4];
        for q in 0..np { let m = g.mean(q); mean[q].0[..5].copy_from_slice(&m); }
        let mut base = g.sim.clone();
        base.rebuild();
        // what an opponent bought this turn is unknown, so do not mark a guess as unplayable
        if g.cur != g.hero() { base.s.fresh = Cards(0); }
        let mut t = Table { base, deals, mean, stage: g.stage, cur: g.cur, first: g.first, hero: g.hero(), near: 0.0, chance: 0.0, speed: 0.0 };
        // Wins alone say little when they are rare, so also look at how close you came. The more often you
        // win, the less that counts.
        let t0 = Instant::now();
        let p = (0..1024u64).into_par_iter().map(|i| (t.play(None, NONE, &[], (1 << 34) + i) >= 1.0) as u32).sum::<u32>() as f32 / 1024.0;
        t.speed = 1024.0 / t0.elapsed().as_secs_f64().max(1e-6);
        t.chance = p as f64;
        t.near = 0.35 * (-p / 0.08).exp();
        t
    }

    /// A copy of the table with one possible set of hidden cards and one set of opponents.
    fn world<'b>(&'b self, plan: &'b [Goal], i: u64) -> Sim<'b> {
        let h = self.hero;
        let mut m: Sim<'b> = self.base;
        let np = m.s.np as usize;
        m.plan = plan;
        m.plan_i = 0;
        m.seed(0x5EED_0000 + i);
        let d = &self.deals[(i.wrapping_mul(0x9E37_79B1) >> 7) as usize % self.deals.len()];
        m.s.hand = d.hand; m.s.dev = d.dev; m.s.bank = d.bank; m.s.deck = d.deck; m.s.deck_n = d.deck_n;
        let mut z = Rng::new(i, 6);
        for q in 0..np { let x = z.below(POOL as u32) as usize; if q != h { m.sit(q, &people()[x]); } }
        for o in 0..np { for q in 0..np {
            let truth = m.s.hand[q].floats();
            m.bel.0[o][q] = if o == q { truth } else if o == h { self.mean[q] } else {
                // the others watched the same game, about half as closely as a perfect counter
                let g = Beliefs::guess(&F8({ let r = m.rate(q); [r[0], r[1], r[2], r[3], r[4], 0.0, 0.0, 0.0] }), m.s.hand[q].total());
                let mut b = F8::ZERO; for k in 0..8 { b.0[k] = 0.5 * (truth.0[k] + g.0[k]); } b
            };
        } }
        m
    }

    /// One game from here. Returns 1 for a win. Otherwise up to `near`, depending on how many rounds
    /// after the winner you would have got there yourself, plus a little for points.
    fn play<'b>(&'b self, mv: Option<Move>, extra: u8, plan: &'b [Goal], i: u64) -> f32 {
        let h = self.hero;
        let mut m = self.world(plan, i);
        let np = m.s.np as usize;
        let goal = m.rules.vp_to_win;
        let mut p = self.cur;
        let mut rolled = false;
        match self.stage {
            Stage::Draft(k, down) => {
                let mut k = k;
                if down { if p == h { m.put_road_d(p, extra as usize); k += 1; m.draft_from(self.first, k, &[], NONE); } }
                else if let Some(Move::Settle(n)) = mv { m.draft_from(self.first, k, &[n], extra); } else { m.draft_from(self.first, k, &[], NONE); }
                p = self.first;
            }
            Stage::PreRoll => { m.make_plans(); m.resume = true; if let Some(x) = mv { m.make(h, x); } }
            Stage::Seven(mask) => {
                m.make_plans();
                for q in 0..np { if mask >> q & 1 == 1 { match mv { Some(x @ Move::Discard(_)) if q == h => m.make(h, x), _ => m.bot_discard(q) } } }
                match mv { Some(x @ Move::Robber(..)) => m.make(p, x), _ => m.bot_robber(p) }
                m.resume = true; rolled = true;
            }
            Stage::Main => {
                m.make_plans();
                m.resume = true; rolled = true;
                match mv { Some(Move::End) => { m.resume = false; rolled = false; p = (p + 1) % np; } Some(x) => m.make(h, x), None => {} }
            }
            Stage::Over(w) => return (w == h) as u8 as f32,
        }
        if p == h && !matches!(self.stage, Stage::Draft(..)) && m.vp(h) >= goal { return 1.0; }
        let mut left = 79 * np;
        let mut lost = false;
        while left > 0 {
            if m.turn(p, rolled) {
                if p == h { return if lost { self.near * 0.5f32.powf((LATE * np - left) as f32 / (3 * np) as f32) } else { 1.0 }; }
                if self.near < 0.02 { break; }
                // someone else won: play on for a while to see how far behind you were
                if !lost { lost = true; left = LATE * np; }
            }
            rolled = false;
            p = (p + 1) % np;
            left -= 1;
        }
        0.002 * m.vp(h) as f32
    }

    /// What a sensible player would do now under this plan.
    fn habit(&self, plan: &[Goal]) -> Option<Move> {
        let mut m = self.world(plan, 0);
        let h = self.hero;
        m.make_plans();
        m.plan_i = 0;
        match self.stage {
            Stage::Main => Some(m.policy_move(h)),
            Stage::PreRoll => Some(if m.s.dev[h].get(KNIGHT) > 0 && !m.s.dev_used { let (x, v) = m.policy_robber(h); Move::Knight(x, v) } else { Move::Roll }),
            Stage::Seven(k) if k >> h & 1 == 1 => { let old = m.s.hand[h]; m.bot_discard(h); Some(Move::Discard(Cards(old.0 - m.s.hand[h].0))) }
            Stage::Seven(_) => { let (x, v) = m.policy_robber(h); Some(Move::Robber(x, v)) }
            _ => None,
        }
    }

    /// The race's winner has to beat the sensible move again, in fresh games, before it is recommended.
    fn settle(&self, r: Vec<Choice>, usual: Option<Move>, plans: &[Vec<Goal>], secs: f64) -> Vec<Choice> {
        let Some(u) = usual else { return r };
        let Some(k) = r.iter().position(|x| x.mv == u) else { return r };
        if k == 0 { return r; }
        let t0 = Instant::now();
        let (a, b) = (&r[0], &r[k]);
        let (mut x, mut y): (Vec<f32>, Vec<f32>) = (vec![], vec![]);
        let mut n = 2048u64;
        let keep = loop {
            let from = (1 << 35) + x.len() as u64;
            let (p, q): (Vec<f32>, Vec<f32>) = (from..from + n).into_par_iter().map(|i| (self.play(Some(a.mv), a.extra, &plans[a.plan], i), self.play(Some(b.mv), b.extra, &plans[b.plan], i))).unzip();
            x.extend(p); y.extend(q);
            let (d, se) = gap(&x, &y);
            if d > 3.0 * se && d > 0.0005 { break false; }
            if d < 0.0 || t0.elapsed().as_secs_f64() > secs { break !(d > 2.0 * se && d > 0.001); }
            n = x.len() as u64;
        };
        if !keep { return r; }
        let mut r = r;
        let x = r.remove(k);
        r.insert(0, x);
        // gaps are now measured from the recommended move
        let g0 = r[0].gap;
        for c in r.iter_mut() { c.gap -= g0; }
        r
    }

    /// The runners-up worth showing, each compared with the recommended move in games nobody was selected on.
    fn compare(&self, r: &[Choice], plans: &[Vec<Goal>], secs: f64) -> Vec<Choice> {
        let mut pick: Vec<&Choice> = vec![];
        let mut kinds = [0; 2];
        for x in &r[1..] {
            // a turn has dozens of possible offers and robber targets: a couple are enough
            let k = match x.mv { Move::Offer(..) => 0, _ => 1 };
            kinds[k] += 1;
            if kinds[k] <= [2, 4][k] { pick.push(x); }
            if pick.len() == 4 { break; }
        }
        if pick.is_empty() { return vec![]; }
        let n = ((secs * self.speed / (pick.len() + 1) as f64) as u64).clamp(512, 60_000);
        let run = |c: &Choice| -> Vec<f32> { (0..n).into_par_iter().map(|i| self.play(Some(c.mv), c.extra, &plans[c.plan], (1 << 37) + i)).collect() };
        let a = run(&r[0]);
        let mut o: Vec<Choice> = pick.into_iter().map(|x| { let (d, se) = gap(&a, &run(x)); Choice { gap: d, se, ..x.clone() } }).collect();
        o.sort_by(|a, b| a.gap.partial_cmp(&b.gap).unwrap());
        o
    }

    /// Plays all candidates in growing batches until time runs out. Best first.
    pub fn race(&self, cands: &[(Move, u8, usize)], plans: &[Vec<Goal>], secs: f64, offset: u64) -> Vec<Choice> {
        let t0 = Instant::now();
        let mut u: Vec<Vec<f32>> = vec![vec![]; cands.len()];
        let mut live: Vec<usize> = (0..cands.len()).collect();
        let mut size = (((secs * self.speed / 3.0) as usize / cands.len().max(1)) / 64 * 64).clamp(64, 1024);
        loop {
            let from = u[live[0]].len();
            let jobs: Vec<(usize, usize)> = live.iter().flat_map(|c| (0..size / 64).map(move |k| (*c, from + 64 * k))).collect();
            let done: Vec<Vec<f32>> = jobs.par_iter().map(|(c, k)| { let (mv, extra, pl) = &cands[*c]; (0..64).map(|j| self.play(Some(*mv), *extra, &plans[*pl], offset + (k + j) as u64)).collect() }).collect();
            for ((c, _), v) in jobs.iter().zip(done) { u[*c].extend(v); }
            let n = u[live[0]].len();
            let top = *live.iter().max_by(|a, b| mean(&u[**a]).partial_cmp(&mean(&u[**b])).unwrap()).unwrap();
            live.retain(|c| { let (d, se) = gap(&u[top], &u[*c]); *c == top || d < 3.0 * se + 1e-9 });
            let used = t0.elapsed().as_secs_f64();
            let same = live.iter().all(|c| cands[*c].0 == cands[top].0 && cands[*c].1 == cands[top].1);
            if used > secs || n >= 400_000 || (same && n >= 1024) { break; }
            // the next batch doubles the games, unless that would overrun the clock
            let rate = used / n as f64;
            size = ((((secs - used) / rate.max(1e-9)) as usize).min(n)).div_ceil(64) * 64;
        }
        let best = (0..cands.len()).filter(|c| live.contains(c)).max_by(|a, b| mean(&u[*a]).partial_cmp(&mean(&u[*b])).unwrap()).unwrap();
        let mut o: Vec<(bool, Choice)> = (0..cands.len()).map(|c| {
            let (g, se) = gap(&u[best][..u[c].len()], &u[c]);
            (live.contains(&c), Choice { mv: cands[c].0, extra: cands[c].1, plan: cands[c].2, win: u[c].iter().filter(|x| **x >= 1.0).count() as f64 / u[c].len() as f64, gap: g, se })
        }).collect();
        o.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.gap.partial_cmp(&b.1.gap).unwrap()));
        // one line per move: its best plan
        let mut r: Vec<Choice> = vec![];
        for (_, x) in o { if !r.iter().any(|y| y.mv == x.mv && y.extra == x.extra) { r.push(x); } }
        r
    }

    /// A few good long-term plans to follow after the move. The first is the one to trust: free play,
    /// unless a plan beats it clearly in fresh games.
    pub fn plans(&self, g: &Game, secs: f64) -> Vec<Vec<Goal>> {
        let h = self.hero;
        let budget = secs * self.speed;
        if matches!(self.stage, Stage::Draft(..) | Stage::Over(_)) || budget < 4000.0 { return vec![vec![]]; }
        let spots = crate::reachable(g.sim.t, &g.sim.s, h, g.st.rules, 3);
        let own: Vec<u8> = (0..NN as u8).filter(|n| g.sim.s.sett[h] >> n & 1 == 1).collect();
        let score = |p: &Vec<Goal>, from: u64, n: u64| -> Vec<f32> { (from..from + n).into_par_iter().map(|i| self.play(None, NONE, p, i)).collect() };
        let depths = if budget < 40_000.0 { 2 } else { 4 };
        let each = 0.75 * budget / depths as f64;
        let mut beam: Vec<Vec<Goal>> = vec![vec![]];
        let mut out: Vec<(f64, Vec<Goal>)> = vec![];
        for depth in 0..depths {
            let mut c: Vec<Vec<Goal>> = vec![];
            for pre in &beam {
                let mut gs = vec![Goal::Army, Goal::Road, Goal::Dev];
                gs.extend(spots.iter().map(|s| Goal::Settle(s.0)));
                gs.extend(own.iter().map(|n| Goal::City(*n)));
                for x in pre { if let Goal::Settle(n) = x { gs.push(Goal::City(*n)); } }
                for x in gs { if x == Goal::Dev || !pre.contains(&x) { let mut p = pre.clone(); p.push(x); if !c.contains(&p) { c.push(p); } } }
            }
            // successive halving within this depth's share of the games
            for (k, keep) in [16usize, 6, 3].into_iter().enumerate() {
                let n = ((each / 3.0 / c.len().max(1) as f64) as u64).clamp(48, 8192);
                let mut v: Vec<(f64, Vec<Goal>)> = c.par_iter().map(|p| (mean(&score(p, (1 << 33) + ((depth as u64) << 24) + ((k as u64) << 20), n)), p.clone())).collect();
                v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                v.truncate(keep);
                c = v.iter().map(|x| x.1.clone()).collect();
                if k == 2 { out.extend(v); }
            }
            beam = c;
        }
        out.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut r: Vec<Vec<Goal>> = vec![];
        for (_, p) in out { if r.len() < 3 && !r.iter().any(|q| q.iter().zip(&p).all(|(a, b)| a == b)) { r.push(p); } }
        // the search always finds something that looked good: check against free play on new dice
        let n = ((0.25 * budget / 4.0) as u64).clamp(256, 40_000);
        let free = score(&vec![], 1 << 36, n);
        let mut v: Vec<(f64, bool, Vec<Goal>)> = r.into_iter().map(|p| { let (d, se) = gap(&score(&p, 1 << 36, n), &free); (d, d > 2.0 * se, p) }).collect();
        v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut r: Vec<Vec<Goal>> = v.iter().filter(|x| x.0 > 0.0).map(|x| x.2.clone()).collect();
        if v.first().is_some_and(|x| x.1) { r.push(vec![]); } else { r.insert(0, vec![]); }
        r
    }
}
fn mean(v: &[f32]) -> f64 { v.iter().map(|x| *x as f64).sum::<f64>() / v.len().max(1) as f64 }
/// Mean difference a - b over the same games, and its standard error.
fn gap(a: &[f32], b: &[f32]) -> (f64, f64) {
    let n = b.len().min(a.len()).max(2) as f64;
    let (mut s, mut q) = (0.0, 0.0);
    for (x, y) in a.iter().zip(b) { let d = (*x - *y) as f64; s += d; q += d * d; }
    let m = s / n;
    (m, ((q / n - m * m).max(0.0) / n).sqrt())
}

/// All legal moves for you right now.
pub fn moves(g: &mut Game) -> Vec<Move> {
    let h = g.hero();
    let np = g.np();
    let hand = g.hand(h);
    let mut v = vec![];
    let spots = |g: &Game| -> Vec<(u8, u8)> {
        let mut o = vec![];
        for x in 0..NH { if x == g.sim.s.robber as usize { continue; }
            let vic: Vec<usize> = (0..np).filter(|q| *q != h && g.sim.touches(*q, x)).collect();
            for q in &vic { if g.hand(*q).total() > 0 { o.push((x as u8, *q as u8)); } }
            if vic.iter().all(|q| g.hand(*q).total() == 0) && !g.sim.touches(h, x) { o.push((x as u8, NONE)); }
        }
        o
    };
    let ready = Cards(g.dev(h).0 - if g.cur == h { g.sim.s.fresh.0 } else { 0 });
    match g.stage {
        Stage::PreRoll if g.cur == h => {
            v.push(Move::Roll);
            if ready.get(KNIGHT) > 0 && !g.sim.s.dev_used { v.extend(spots(g).into_iter().map(|(x, q)| Move::Knight(x, q))); }
        }
        Stage::Seven(m) if m >> h & 1 == 1 => {
            fn rec(c: Cards, i: usize, n: u32, cur: Cards, v: &mut Vec<Move>) {
                if n == 0 { v.push(Move::Discard(cur)); return; }
                if i == 5 { return; }
                for k in 0..=c.get(i).min(n as u8) { let mut x = cur; x.add(i, k); rec(c, i + 1, n - k as u32, x, v); }
            }
            rec(hand, 0, hand.total() / 2, Cards(0), &mut v);
        }
        Stage::Seven(_) if g.cur == h => v.extend(spots(g).into_iter().map(|(x, q)| Move::Robber(x, q))),
        Stage::Main if g.cur == h => {
            v.push(Move::End);
            let sides = g.sim.open_sides(h);
            let bits = |mut x: u128| { let mut o = vec![]; while x != 0 { o.push(x.trailing_zeros() as u8); x &= x - 1; } o };
            if hand.has(Cards::new(ROAD)) && g.sim.s.roads[h].count_ones() < 15 { v.extend(bits(sides).into_iter().map(Move::Road)); }
            if hand.has(Cards::new(SETTLE)) && g.sim.s.sett[h].count_ones() < 5 { v.extend(bits(g.sim.open_corners(h) as u128).into_iter().map(Move::Settle)); }
            if hand.has(Cards::new(CITY)) && g.sim.s.city[h].count_ones() < 4 { v.extend(bits(g.sim.s.sett[h] as u128).into_iter().map(Move::City)); }
            if hand.has(Cards::new(DEV)) && g.sim.s.deck_n > 0 { v.push(Move::Buy); }
            let r = g.sim.ratio(h);
            for a in 0..5 { for b in 0..5 { if a != b && hand.get(a) >= r[a] && g.sim.s.bank.get(b) > 0 { v.push(Move::Bank(a as u8, r[a], b as u8)); } } }
            let win = g.st.rules.vp_to_win;
            if g.sim.offers < 4 && g.sim.vis(h) + 2 <= win {
                let mut held = [0f32; 5];
                for q in 0..np { if q != h && g.sim.vis(q) + 2 <= win { let m = g.mean(q); for i in 0..5 { held[i] += m[i]; } } }
                for m in 0..5u8 { for a in 0..5u8 { for n in 1..=2u8 {
                    if m != a && hand.get(a as usize) >= n && held[m as usize] > 0.15 && !g.refused.iter().any(|x| x.0 == m && x.1 == a && x.2 >= n) { v.push(Move::Offer(m, a, n)); }
                } } }
            }
            if !g.sim.s.dev_used {
                if ready.get(KNIGHT) > 0 { v.extend(spots(g).into_iter().map(|(x, q)| Move::Knight(x, q))); }
                if ready.get(MONO) > 0 { v.extend((0..5).map(Move::Monopoly)); }
                if ready.get(YOP) > 0 { for a in 0..5u8 { for b in a..5u8 { if g.sim.s.bank.get(a as usize) > (a == b) as u8 && g.sim.s.bank.get(b as usize) > 0 { v.push(Move::Plenty(a, b)); } } } }
                let left = 15 - g.sim.s.roads[h].count_ones();
                if ready.get(RB) > 0 && left > 0 {
                    for a in bits(sides) {
                        if left == 1 { v.push(Move::Roads(a, NONE)); continue; }
                        let mut s = g.sim.clone(); s.put_road_d(h, a as usize);
                        for b in bits(s.open_sides(h)) { if !v.contains(&Move::Roads(b, a)) { v.push(Move::Roads(a, b)); } }
                    }
                }
            }
        }
        _ => {}
    }
    v
}

// ---------- words ----------
pub fn corner_code(t: &Topo, n: usize) -> String { for h in 0..NH { if let Some(k) = t.hex_nodes[h].iter().position(|x| *x as usize == n) { return format!("{h}:{}", CORNERS[k]); } } "?".into() }
pub fn side_code(t: &Topo, e: usize) -> String { for h in 0..NH { if let Some(k) = t.hex_edges[h].iter().position(|x| *x as usize == e) { return format!("{h}:{}", SIDES[k]); } } "?".into() }
fn side_words(g: &Game, e: usize) -> String {
    let t = g.sim.t; let b = &g.st.b;
    let hs: Vec<String> = (0..NH).filter(|h| t.hex_edges[*h].contains(&(e as u8))).map(|h| b.hex_name(h)).collect();
    if hs.len() == 2 { return format!("between {} and {}", hs[0], hs[1]); }
    let [x, y] = t.edge_nodes[e];
    let far = |n: u8| b.node_name(t, n as usize);
    format!("on the coast of {}, from the corner [{}] to the corner [{}]", hs[0], far(x), far(y))
}
fn victim(g: &Game, v: u8) -> String { if v == NONE { String::new() } else { format!(" and rob {}", g.name(v as usize)) } }
pub fn words(g: &Game, mv: &Move, extra: u8) -> String {
    let t = g.sim.t; let b = &g.st.b;
    match *mv {
        Move::Roll => "Roll the dice".into(),
        Move::End => "End your turn".into(),
        Move::Settle(n) => format!("{} a settlement on the corner [{}] ({}){}", if matches!(g.stage, Stage::Draft(..)) { "Place" } else { "Build" }, b.node_name(t, n as usize), corner_code(t, n as usize), if extra == NONE { String::new() } else { format!(", with its road {} ({})", side_words(g, extra as usize), side_code(t, extra as usize)) }),
        Move::City(n) => format!("Upgrade the settlement on [{}] to a city ({})", b.node_name(t, n as usize), corner_code(t, n as usize)),
        Move::Road(e) => format!("Build a road {} ({})", side_words(g, e as usize), side_code(t, e as usize)),
        Move::Buy => "Buy a development card".into(),
        Move::Bank(a, n, m) => format!("Trade {n} {} for 1 {} with the {}", RES[a as usize], RES[m as usize], if n == 4 { "bank" } else { "bank, using your port" }),
        Move::Offer(m, a, n) => format!("Offer the table {n} {} for 1 {}", RES[a as usize], RES[m as usize]),
        Move::Deal(q, a, c) => format!("Give {} {} for {}", g.name(q as usize), list(a), list(c)),
        Move::Knight(h, v) => format!("Play a knight: robber to {} (hex {h}){}", b.hex_name(h as usize), victim(g, v)),
        Move::Robber(h, v) => format!("Move the robber to {} (hex {h}){}", b.hex_name(h as usize), victim(g, v)),
        Move::Roads(a, c) => format!("Play Road Building: one road {} ({}){}", side_words(g, a as usize), side_code(t, a as usize), if c == NONE { String::new() } else { format!(", then one {} ({})", side_words(g, c as usize), side_code(t, c as usize)) }),
        Move::Plenty(a, c) => format!("Play Year of Plenty: take {} and {}", RES[a as usize], RES[c as usize]),
        Move::Monopoly(k) => format!("Play Monopoly and name {}", RES[k as usize]),
        Move::Discard(c) => format!("Discard {}", list(c)),
    }
}
/// The line to log once it is done. `<...>` marks what only the table can tell.
pub fn event(g: &Game, mv: &Move, extra: u8) -> String {
    let t = g.sim.t;
    let steal = |v: u8| if v == NONE { " steal nobody".to_string() } else { format!(" steal {} <card>", g.name(v as usize)) };
    match *mv {
        Move::Roll => "roll <number>".into(),
        Move::End => "end".into(),
        Move::Settle(n) => format!("settle {}{}", corner_code(t, n as usize), if extra == NONE { String::new() } else { format!(" road {}", side_code(t, extra as usize)) }),
        Move::City(n) => format!("city {}", corner_code(t, n as usize)),
        Move::Road(e) => format!("road {}", side_code(t, e as usize)),
        Move::Buy => "buy <card>".into(),
        Move::Bank(a, n, m) => format!("bank give {} {n} get {} 1", RES[a as usize], RES[m as usize]),
        Move::Offer(m, a, n) => format!("trade <player> give {} {n} get {} 1", RES[a as usize], RES[m as usize]),
        Move::Deal(q, a, c) => format!("trade {} give {} get {}", g.name(q as usize), event_cards(a), event_cards(c)),
        Move::Knight(h, v) => format!("play knight {h}{}", steal(v)),
        Move::Robber(h, v) => format!("robber {h}{}", steal(v)),
        Move::Roads(a, c) => format!("play roads {}{}", side_code(t, a as usize), if c == NONE { String::new() } else { format!(" {}", side_code(t, c as usize)) }),
        Move::Plenty(a, c) => format!("play plenty {} {}", RES[a as usize], RES[c as usize]),
        Move::Monopoly(k) => format!("play monopoly {} <player count ...>", RES[k as usize]),
        Move::Discard(c) => format!("discard {} {}", g.name(g.hero()), event_cards(c)),
    }
}

pub fn status(g: &Game) -> String {
    let mut o = String::new();
    let s = &g.sim.s;
    let what = match g.stage {
        Stage::Draft(k, down) => format!("opening placement {} of {}: {} places {}", k + 1, 2 * g.np(), g.name(g.cur), if down { "a road" } else { "a settlement and road" }),
        Stage::PreRoll => format!("{} to roll", g.name(g.cur)),
        Stage::Seven(0) => format!("7 rolled: {} moves the robber", g.name(g.cur)),
        Stage::Seven(m) => format!("7 rolled: {} must discard half", (0..g.np()).filter(|p| m >> p & 1 == 1).map(|p| g.name(p)).collect::<Vec<_>>().join(" and ")),
        Stage::Main => format!("{} has rolled and can build and trade", g.name(g.cur)),
        Stage::Over(p) => format!("{} has won", g.name(p)),
    };
    o += &format!("{what}. {} events so far. Robber on {} (hex {}).\n", g.events, g.st.b.hex_name(s.robber as usize), s.robber);
    for p in 0..g.np() {
        let me = p == g.hero();
        o += &format!("  {:8}{} {} points | {} settlements, {} cities, {} roads (longest {}{}) | {} knights{} | ", g.name(p), if me { " (you)" } else { "      " }, g.points(p), s.sett[p].count_ones(), s.city[p].count_ones(), s.roads[p].count_ones(), s.road_len[p], if s.road_own == p as u8 { ", has the title" } else { "" }, s.knights[p], if s.army_own == p as u8 { ", largest army" } else { "" });
        if me { let d = g.dev(p); o += &format!("cards: {}{}\n", list(g.hand(p)), if d.total() > 0 { format!(" | development: {}", (0..5).filter(|i| d.get(*i) > 0).map(|i| format!("{} {}", d.get(i), DEVS[i])).collect::<Vec<_>>().join(", ")) } else { String::new() }); }
        else { let m = g.mean(p); let n = g.hand(p).total(); o += &format!("{n} cards{}{}\n", if n > 0 { format!(", probably {}", (0..5).filter(|i| m[*i] >= 0.25).map(|i| format!("{:.1} {}", m[i], RES[i])).collect::<Vec<_>>().join(", ")) } else { String::new() }, if g.dev(p).total() > 0 { format!(" | {} development cards", g.dev(p).total()) } else { String::new() }); }
    }
    for w in g.warnings.iter().rev().take(3) { o += &format!("  check: {w}\n"); }
    o
}

fn percent(x: f64) -> String { if x > 0.0 && x < 0.0095 { format!("{:.1}%", 100.0 * x) } else { format!("{:.0}%", 100.0 * x) } }

/// The best move now, with the runners-up.
pub fn best<'a>(g: &Game<'a>, plans: &[Vec<Goal>], secs: f64) -> Vec<Choice> {
    let mut g = g.clone();
    let t = Table::new(&g);
    if let Stage::Draft(_, down) = g.stage {
        let topo = g.sim.t;
        let roads = |g: &Game, n: usize| -> Vec<u8> { (0..topo.node_deg[n] as usize).map(|k| topo.node_edge[n][k]).filter(|e| g.sim.s.all_roads >> e & 1 == 0).collect() };
        if down { let c: Vec<_> = roads(&g, g.settled).into_iter().map(|e| (Move::Road(e), e, 0)).collect(); return t.race(&c, plans, secs, 0); }
        let mut n: Vec<u8> = (0..NN as u8).filter(|n| g.sim.s.blocked >> n & 1 == 0).collect();
        n.sort_by_key(|n| -(10 * g.st.b.node_pips[*n as usize] as i32 + 5 * (g.st.b.port[*n as usize] > 0) as i32));
        n.truncate(20);
        let c: Vec<_> = n.iter().map(|n| (Move::Settle(*n), NONE, 0)).collect();
        let r = t.race(&c, plans, secs * 0.7, 0);
        let Move::Settle(b) = r[0].mv else { return r };
        let c: Vec<_> = roads(&g, b as usize).into_iter().map(|e| (Move::Settle(b), e, 0)).collect();
        let q = t.race(&c, plans, secs * 0.3, 1 << 30);
        let mut o = vec![Choice { win: r[0].win, ..q[0].clone() }];
        o.extend(r.into_iter().skip(1));
        return o;
    }
    let m = moves(&mut g);
    if m.is_empty() { return vec![]; }
    if m.len() == 1 { return vec![Choice { mv: m[0], extra: NONE, plan: 0, win: t.chance, gap: 0.0, se: 0.0 }]; }
    // with little time, only try moves under the plan we trust
    let np = if (m.len() * plans.len() * 128) as f64 > secs * t.speed { 1 } else { plans.len() };
    let mut c = vec![];
    for x in m { for k in 0..np { c.push((x, NONE, k)); } }
    let r = t.race(&c, plans, secs * 0.7, 0);
    t.settle(r, t.habit(&plans[0]), plans, secs * 0.3)
}

fn certain(mv: &Move) -> bool { matches!(mv, Move::Settle(_) | Move::City(_) | Move::Road(_) | Move::Bank(..) | Move::Roads(..) | Move::Plenty(..)) }

/// The rest of the turn, up to the first thing only the table can decide.
fn script<'a>(g: &Game<'a>, plans: &[Vec<Goal>], secs: f64, follow: f64) -> (Vec<(String, String, Move)>, Vec<Choice>, Game<'a>) {
    let mut g = g.clone();
    let first = best(&g, plans, secs);
    let mut steps = vec![];
    let mut cur = first.clone();
    while let Some(x) = cur.first() {
        steps.push((words(&g, &x.mv, x.extra), event(&g, &x.mv, x.extra), x.mv));
        if !certain(&x.mv) || steps.len() > 8 { break; }
        let e = event(&g, &x.mv, x.extra);
        if g.apply(&e).is_err() || matches!(g.stage, Stage::Over(_) | Stage::Draft(..)) { break; }
        cur = best(&g, plans, follow);
    }
    (steps, first, g)
}

pub fn advise(g: &Game, secs: f64, ahead: bool) -> String {
    let mut o = status(g);
    let h = g.hero();
    if let Stage::Over(_) = g.stage { return o; }
    let mine = g.cur == h || matches!(g.stage, Stage::Seven(m) if m >> h & 1 == 1);
    if !mine { o += &watch(g, secs); return o; }
    let t = Table::new(g);
    let plans = t.plans(g, secs * 0.35);
    let (steps, opts, after) = script(g, &plans, secs * 0.45, secs * 0.1);
    o += "\nDO THIS\n";
    for (i, (w, ..)) in steps.iter().enumerate() { o += &format!("  {}. {w}\n", i + 1); }
    o += "then log\n";
    for (_, e, _) in &steps { o += &format!("  {e}\n"); }
    let b = &opts[0];
    if let Some((_, _, Move::Offer(m, a, n))) = steps.last() {
        let (m, a, n) = (*m, *a, *n);
        let mut g2 = after.clone();
        let r = format!("refused give {} {n} get {} 1", RES[a as usize], RES[m as usize]);
        if g2.apply(&r).is_ok() {
            let (s, _, _) = script(&g2, &plans, secs * 0.15, secs * 0.05);
            o += &format!("if nobody accepts (log: {r})\n");
            for (w, ..) in s { o += &format!("  {w}\n"); }
        }
    }
    o += &format!("\nchance of winning: {}\n", percent(b.win));
    let others = if opts.len() > 1 { t.compare(&opts, &plans, secs * 0.12) } else { vec![] };
    if !others.is_empty() {
        o += if t.near > 0.05 { "other moves, compared with this one (points of winning chance; you are far behind, so coming close counts too)\n" } else { "other moves, compared with this one (points of winning chance)\n" };
        for x in &others {
            let (d, e) = (-100.0 * x.gap, 200.0 * x.se);
            o += &format!("  {}  {}\n", if d > e { format!("possibly {d:.1} better (±{e:.1})") } else if d.abs() <= e { format!("about equal (within {:.1})", e.max(0.1)) } else { format!("{:.1} worse (±{:.1})", -d, e) }, words(g, &x.mv, x.extra));
        }
    }
    let plan = &plans[b.plan];
    if !plan.is_empty() { o += &format!("plan behind it: {}\n", crate::plan_name(g.sim.t, &g.st.b, plan)); }
    if ahead && b.mv == Move::Roll { o += &after_roll(g, &plans, secs * 0.6); }
    o
}

/// What to do for each roll, so you do not have to ask again straight away.
fn after_roll(g: &Game, plans: &[Vec<Goal>], secs: f64) -> String {
    let h = g.hero();
    let mut groups: Vec<(Cards, Vec<usize>)> = vec![];
    for r in (2..=12).filter(|r| *r != 7) { let c = g.sim.income(h, r); if let Some(x) = groups.iter_mut().find(|x| x.0 == c) { x.1.push(r); } else { groups.push((c, vec![r])); } }
    groups.push((Cards(0), vec![7]));
    groups.sort_by_key(|x| (x.1 == [7], x.0 .0 == 0, x.1[0]));
    let each = secs / groups.len() as f64;
    let mut o = String::from("\nAFTER THE ROLL\n");
    for (c, rs) in groups {
        let mut g2 = g.clone();
        let r = *rs.iter().max_by_key(|r| PIPS[**r]).unwrap();
        if g2.apply(&format!("roll {r}")).is_err() { continue; }
        let name = rs.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(", ");
        if let Stage::Seven(m) = g2.stage { if m != 0 && m >> h & 1 == 0 { for q in 0..g2.np() { if m >> q & 1 == 1 { let n = g2.name(q).to_string(); let _ = g2.apply(&format!("discard {n} ?")); } } } }
        let (s, _, _) = script(&g2, plans, each * 0.6, each * 0.2);
        o += &format!("  {name}{}: {}\n", if c.0 > 0 { format!(" (you get {})", list(c)) } else if r == 7 { String::new() } else { " (nothing for you)".into() }, s.into_iter().map(|x| x.0).collect::<Vec<_>>().join("; "));
    }
    o
}

/// On someone else's turn: which offers to take.
fn watch(g: &Game, secs: f64) -> String {
    let h = g.hero();
    if g.stage != Stage::Main || g.hand(h).total() == 0 { return format!("\nWait: it is {}'s turn. Log what they do.\n", g.name(g.cur)); }
    let r = judge(g, None, secs);
    let good: Vec<&(Cards, Cards, f64, f64)> = r.iter().filter(|x| x.2 > 2.0 * x.3).take(6).collect();
    let mut o = format!("\nWait: it is {}'s turn. Log what they do.\n", g.name(g.cur));
    if good.is_empty() { o += &format!("No one-for-one trade with {} is clearly good for you. If they offer one, check it with `answer`.\n", g.name(g.cur)); }
    else { o += &format!("If {} offers a trade, accept these (gain in winning chance), refuse other one-for-one swaps:\n", g.name(g.cur)); for x in good { o += &format!("  +{:.1}  give {} for {}\n", 100.0 * x.2, list(x.0), list(x.1)); } }
    o
}
/// Value of trades with the player whose turn it is: (you give, you get, gain, error), best first.
fn judge(g: &Game, only: Option<(Cards, Cards)>, secs: f64) -> Vec<(Cards, Cards, f64, f64)> {
    let h = g.hero(); let q = g.cur;
    let mut list = vec![];
    if let Some(x) = only { list.push(x); } else {
        let m = g.mean(q);
        for a in 0..5 { for b in 0..5 { if a != b && g.hand(h).get(a) > 0 && m[b] > 0.15 { list.push((Cards(1 << (8 * a)), Cards(1 << (8 * b)))); } } }
    }
    let each = secs / list.len().max(1) as f64;
    let mut o = vec![];
    for (give, get) in list {
        let mut g2 = g.clone();
        if g2.suppose(q, get).is_err() { continue; }
        let t = Table::new(&g2);
        let plans = [vec![]];
        let n = ((each * 25_000.0 * rayon::current_num_threads() as f64) as u64).clamp(1024, 60_000);
        let (a, b): (Vec<f32>, Vec<f32>) = (0..n).into_par_iter().map(|i| (t.play(Some(Move::Deal(q as u8, give, get)), NONE, &plans[0], i), t.play(None, NONE, &plans[0], i))).unzip();
        let (d, se) = gap(&a, &b);
        o.push((give, get, d, se));
    }
    o.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
    o
}
/// Someone offers you a trade: take it?
pub fn answer(g: &Game, w: &[&str], secs: f64) -> Result<String, String> {
    let who = w.first().ok_or("write: answer <file> <player> gives <cards> wants <cards>")?;
    let q = g.st.names.iter().position(|n| n == who).ok_or_else(|| format!("unknown player '{who}'"))?;
    if q != g.cur { return Err(format!("only the player whose turn it is can trade, and that is {}", g.name(g.cur))); }
    if q == g.hero() { return Err("that is you: use advise".into()); }
    let (get, give) = parse_offer(&w[1..])?;
    if !g.hand(g.hero()).has(give) { return Err(format!("you do not have {}: your cards are {}", list(give), list(g.hand(g.hero())))); }
    let mut g2 = g.clone();
    g2.suppose(q, get)?;
    let r = judge(&g2, Some((give, get)), secs);
    let x = r.first().ok_or("cannot judge that trade")?;
    let v = if x.2 > x.3 { "ACCEPT" } else { "REFUSE" };
    Ok(format!("{v}: {} for {} changes your winning chance by {:+.1} ±{:.1} points\nif you accept, log: trade {} give {} get {}\n", list(give), list(get), 100.0 * x.2, 200.0 * x.3, g.name(g.hero()), event_cards(get), event_cards(give)))
}
