//! Game state, rules and the bot policy. No heap allocation anywhere in the hot loop.
use crate::board::*;
use crate::rng::Rng;

pub const KNIGHT: usize = 0;
pub const VPC: usize = 1;
pub const RB: usize = 2;
pub const YOP: usize = 3;
pub const MONO: usize = 4;
pub const DEV_FULL: [u8; 5] = [14, 5, 2, 2, 2];
pub const ROAD: [u8; 5] = [1, 1, 0, 0, 0];
pub const SETTLE: [u8; 5] = [1, 1, 1, 1, 0];
pub const CITY: [u8; 5] = [0, 0, 0, 2, 3];
pub const DEV: [u8; 5] = [0, 0, 1, 1, 1];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Goal { Settle(u8), City(u8), Road, Army, Dev }

/// Bot style. Every number is tuned by self-play (`catan tune`).
#[derive(Clone, Copy, Debug)]
pub struct Style { pub city: f32, pub settle: f32, pub dev: f32, pub road: f32, pub prod: f32, pub t0: f32, pub army: f32, pub port: f32, pub divers: f32, pub win: f32 }
pub const STYLE_LEN: usize = 10;
impl Style {
    pub const DEFAULT: Style = Style { city: 0.358, settle: 0.675, dev: 0.288, road: 0.340, prod: 9.77, t0: 0.253, army: 0.582, port: 0.424, divers: 1.629, win: 6.17 };
    pub fn to_arr(&self) -> [f32; STYLE_LEN] { [self.city, self.settle, self.dev, self.road, self.prod, self.t0, self.army, self.port, self.divers, self.win] }
    pub fn from_arr(a: [f32; STYLE_LEN]) -> Style { Style { city: a[0], settle: a[1], dev: a[2], road: a[3], prod: a[4], t0: a[5], army: a[6], port: a[7], divers: a[8], win: a[9] } }
}

#[derive(Clone, Copy)]
pub struct Rules { pub distance: bool, pub accept: f32, pub vp_to_win: u8 }

#[derive(Clone, Copy)]
pub struct State {
    pub np: u8,
    pub sett: [u64; 4],
    pub city: [u64; 4],
    pub roads: [u128; 4],
    pub all_roads: u128,
    pub occ: u64,
    pub blocked: u64,
    pub hand: [[u8; 5]; 4],
    pub bank: [u8; 5],
    pub dev: [[u8; 5]; 4],
    pub fresh: [u8; 5],
    pub deck: [u8; 25],
    pub deck_n: u8,
    pub knights: [u8; 4],
    pub road_len: [u8; 4],
    pub road_own: u8,
    pub army_own: u8,
    pub robber: u8,
    pub rate: [[f32; 5]; 4],
    pub ratio: [[u8; 5]; 4],
    pub want: [[u8; 5]; 4],
    pub dev_used: bool,
}

#[derive(Clone, Copy)]
struct Reach { n: u8, node: [u8; 54], dist: [u8; 54], first: [u8; 54] }

#[derive(Clone, Copy)]
struct Target { goal: Goal, dist: u8, edge: u8, cost: [u8; 5], score: f32 }

pub struct Sim<'a> {
    pub t: &'a Topo,
    pub b: &'a Board,
    pub rules: Rules,
    pub style: [Style; 4],
    pub s: State,
    pub dice: Rng,
    pub rng: Rng,
    pub deck: Rng,
    /// scripted goals for one player, followed in order, then free play
    pub hero: usize,
    pub plan: &'a [Goal],
    pub plan_i: usize,
    reach: [Reach; 4],
    dirty: [bool; 4],
    pub plan_done: [u8; 12],
    pub round: u8,
    pub gained: [[u16; 5]; 4],
    pub trades: u16,
}

#[inline(always)]
fn total(h: &[u8; 5]) -> u32 { h[0] as u32 + h[1] as u32 + h[2] as u32 + h[3] as u32 + h[4] as u32 }
#[inline(always)]
fn has(h: &[u8; 5], c: &[u8; 5]) -> bool { h[0] >= c[0] && h[1] >= c[1] && h[2] >= c[2] && h[3] >= c[3] && h[4] >= c[4] }

/// Longest trail that starts at `n` using only `own` edges, stopping at enemy corners.
fn go(t: &Topo, mut own: u128, enemy: u64, mut n: usize) -> u8 {
    let mut len = 0;
    loop {
        let e = own & t.edge_nbr[n];
        if e == 0 { return len; }
        if e & (e - 1) == 0 {
            // single way forward: walk it without recursion
            let i = e.trailing_zeros() as usize;
            let [a, b] = t.edge_nodes[i];
            n = (a as usize) ^ (b as usize) ^ n;
            own ^= e;
            len += 1;
            if enemy >> n & 1 == 1 { return len; }
            continue;
        }
        let mut best = 0;
        let mut x = e;
        while x != 0 {
            let i = x.trailing_zeros() as usize; x &= x - 1;
            let [a, b] = t.edge_nodes[i];
            let m = (a as usize) ^ (b as usize) ^ n;
            let l = 1 + if enemy >> m & 1 == 1 { 0 } else { go(t, own & !(1 << i), enemy, m) };
            if l > best { best = l; }
        }
        return len + best;
    }
}

/// Expected rounds until `need` is affordable, letting surplus convert at `inv` (1/ratio).
/// f(T) is concave and increasing, so Newton from T=0 converges monotonically in a few steps.
#[inline(always)]
pub fn eta(hand: &[u8; 5], need: &[u8; 5], rate: &[f32; 5], inv: &[f32; 5]) -> f32 {
    let mut d = [0f32; 5];
    let mut short = false;
    for i in 0..5 { d[i] = need[i] as f32 - hand[i] as f32; short |= d[i] > 0.0; }
    if !short { return 0.0; }
    let mut t = 0f32;
    for _ in 0..7 {
        let (mut f, mut sl) = (0f32, 0f32);
        for i in 0..5 {
            let x = d[i] - rate[i] * t;
            let k = if x > 0.0 { 1.0 } else { inv[i] };
            f -= x * k;
            sl += rate[i] * k;
        }
        if f >= -1e-3 { break; }
        if sl < 1e-4 { return 60.0; }
        t -= f / sl;
        if t > 60.0 { return 60.0; }
    }
    t + 0.35
}

impl<'a> Sim<'a> {
    pub fn new(t: &'a Topo, b: &'a Board, rules: Rules, style: [Style; 4], s: State, seed: u64, hero: usize, plan: &'a [Goal]) -> Sim<'a> {
        Sim { t, b, rules, style, s, dice: Rng::new(seed, 1), rng: Rng::new(seed, 2), deck: Rng::new(seed, 4), hero, plan, plan_i: 0,
            reach: [Reach { n: 0, node: [0; 54], dist: [0; 54], first: [0; 54] }; 4], dirty: [true; 4],
            plan_done: [NONE; 12], round: 0, gained: [[0; 5]; 4], trades: 0 }
    }

    // ---------- scoring ----------
    #[inline(always)]
    pub fn vis(&self, p: usize) -> u8 {
        let s = &self.s;
        s.sett[p].count_ones() as u8 + 2 * s.city[p].count_ones() as u8 + 2 * (s.road_own == p as u8) as u8 + 2 * (s.army_own == p as u8) as u8
    }
    #[inline(always)]
    pub fn vp(&self, p: usize) -> u8 { self.vis(p) + self.s.dev[p][VPC] }
    #[inline(always)]
    fn won(&self, p: usize) -> bool { self.vp(p) >= self.rules.vp_to_win }

    // ---------- bookkeeping ----------
    pub fn refresh(&mut self, p: usize) {
        let s = &mut self.s;
        let mut pips = [0u8; 5];
        let mut blk = [0u8; 5];
        let mut ratio = [4u8; 5];
        for (set, m) in [(s.sett[p], 1u8), (s.city[p], 2u8)] {
            let mut x = set;
            while x != 0 {
                let n = x.trailing_zeros() as usize; x &= x - 1;
                for i in 0..5 { pips[i] += self.b.node_cnt[n][i] * m; }
                match self.b.port[n] {
                    0 => {}
                    6 => for q in ratio.iter_mut() { *q = (*q).min(3) },
                    k => ratio[k as usize - 1] = 2,
                }
            }
        }
        let h = s.robber as usize;
        if self.b.res[h] < 5 {
            for &n in &self.t.hex_nodes[h] { blk[self.b.res[h] as usize] += PIPS[self.b.num[h] as usize] * ((s.sett[p] >> n & 1) as u8 + 2 * (s.city[p] >> n & 1) as u8); }
        }
        let k = s.np as f32 / 36.0;
        let mut r = [0f32; 5];
        for i in 0..5 { r[i] = (pips[i] as f32 - 0.6 * blk[i] as f32) * k; }
        s.rate[p] = r;
        s.ratio[p] = ratio;
    }

    pub fn longest(&self, p: usize) -> u8 { self.longest_of(self.s.roads[p], self.s.occ & !(self.s.sett[p] | self.s.city[p])) }
    fn longest_of(&self, own: u128, enemy: u64) -> u8 {
        if own == 0 { return 0; }
        let mut nodes = 0u64;
        let mut e = own;
        while e != 0 { let i = e.trailing_zeros() as usize; e &= e - 1; let [a, b] = self.t.edge_nodes[i]; nodes |= 1 << a | 1 << b; }
        // A longest trail can always start at an end, a junction or a cut point; plain degree-2 nodes are needed only for pure loops.
        let mut best = 0;
        let mut any = false;
        let mut x = nodes;
        while x != 0 {
            let n = x.trailing_zeros() as usize; x &= x - 1;
            if (own & self.t.edge_nbr[n]).count_ones() != 2 || enemy >> n & 1 == 1 { any = true; best = best.max(go(self.t, own, enemy, n)); }
        }
        let count = own.count_ones() as u8;
        if !any || (best < count && best < 15 && count >= 6) {
            let mut x = nodes;
            while x != 0 { let n = x.trailing_zeros() as usize; x &= x - 1; best = best.max(go(self.t, own, enemy, n)); }
        }
        best
    }

    /// Road length after adding edge `e` (not yet in the set). Only trails through `e` can beat the old record.
    fn len_with(&self, p: usize, e: usize) -> u8 {
        let own = self.s.roads[p];
        let enemy = self.s.occ & !(self.s.sett[p] | self.s.city[p]);
        let [a, b] = self.t.edge_nodes[e];
        let (a, b) = (a as usize, b as usize);
        let base = self.s.road_len[p];
        let (ea, eb) = (enemy >> a & 1 == 1, enemy >> b & 1 == 1);
        let da = if ea { 0 } else { go(self.t, own, enemy, a) };
        let db = if eb { 0 } else { go(self.t, own, enemy, b) };
        if da > 0 && db > 0 {
            // both ends already have roads: if they are connected the two halves may share edges
            let (mut seen, mut front) = (1u64 << a, 1u64 << a);
            while front != 0 {
                let n = front.trailing_zeros() as usize; front &= front - 1;
                if enemy >> n & 1 == 1 { continue; }
                let mut x = own & self.t.edge_nbr[n];
                while x != 0 { let i = x.trailing_zeros() as usize; x &= x - 1; let [c, d] = self.t.edge_nodes[i]; let m = (c ^ d) as usize ^ n; if seen >> m & 1 == 0 { seen |= 1 << m; front |= 1 << m; } }
            }
            if seen >> b & 1 == 1 { return self.longest_of(own | 1 << e, enemy).max(base); }
        }
        base.max(1 + da + db)
    }

    fn road_title(&mut self) {
        let s = &mut self.s;
        let np = s.np as usize;
        let mx = *s.road_len[..np].iter().max().unwrap();
        if s.road_own != NONE && s.road_len[s.road_own as usize] == mx && mx >= 5 { return; }
        if mx < 5 { s.road_own = NONE; return; }
        let c = s.road_len[..np].iter().filter(|x| **x == mx).count();
        s.road_own = if c == 1 { s.road_len[..np].iter().position(|x| *x == mx).unwrap() as u8 } else { NONE };
    }

    #[inline(always)]
    fn pay(&mut self, p: usize, c: &[u8; 5]) { for i in 0..5 { self.s.hand[p][i] -= c[i]; self.s.bank[i] += c[i]; } }

    pub fn put_road(&mut self, p: usize, e: usize) {
        let l = self.len_with(p, e);
        self.s.roads[p] |= 1 << e;
        self.s.all_roads |= 1 << e;
        self.s.road_len[p] = l;
        self.road_title();
        self.dirty = [true; 4];
    }
    pub fn put_settle(&mut self, p: usize, n: usize) {
        self.s.sett[p] |= 1 << n;
        self.s.occ |= 1 << n;
        self.s.blocked |= 1 << n;
        if self.rules.distance { self.s.blocked |= self.t.nbr[n]; }
        for q in 0..self.s.np as usize {
            if q != p && (self.s.roads[q] & self.t.edge_nbr[n]).count_ones() >= 2 { self.s.road_len[q] = self.longest(q); }
        }
        self.road_title();
        self.refresh(p);
        self.dirty = [true; 4];
    }
    fn put_city(&mut self, p: usize, n: usize) {
        self.s.sett[p] &= !(1 << n);
        self.s.city[p] |= 1 << n;
        self.refresh(p);
    }

    // ---------- map search ----------
    fn build_reach(&mut self, p: usize) {
        if !self.dirty[p] { return; }
        self.dirty[p] = false;
        let s = &self.s;
        let mine = s.sett[p] | s.city[p];
        let enemy = s.occ & !mine;
        let mut src = mine;
        let mut e = s.roads[p];
        while e != 0 { let i = e.trailing_zeros() as usize; e &= e - 1; let [a, b] = self.t.edge_nodes[i]; src |= 1 << a | 1 << b; }
        let mut seen = src;
        let mut first = [NONE; 54];
        let mut r = Reach { n: 0, node: [0; 54], dist: [0; 54], first: [0; 54] };
        let mut level = src;
        for d in 0..5u8 {
            let mut next = 0u64;
            let mut x = level;
            while x != 0 {
                let n = x.trailing_zeros() as usize; x &= x - 1;
                if s.blocked >> n & 1 == 0 { let k = r.n as usize; r.node[k] = n as u8; r.dist[k] = d; r.first[k] = first[n]; r.n += 1; }
                if enemy >> n & 1 == 1 || d >= 4 { continue; }
                for k in 0..self.t.node_deg[n] as usize {
                    let (m, e) = (self.t.node_adj[n][k] as usize, self.t.node_edge[n][k]);
                    if seen >> m & 1 == 1 || s.all_roads >> e & 1 == 1 { continue; }
                    seen |= 1 << m; next |= 1 << m;
                    first[m] = if d == 0 { e } else { first[n] };
                }
            }
            level = next;
        }
        self.reach[p] = r;
    }

    /// Edge that most extends p's longest road, or NONE when nothing helps.
    fn best_extension(&mut self, p: usize) -> u8 {
        let mine = self.s.sett[p] | self.s.city[p];
        let enemy = self.s.occ & !mine;
        let own = self.s.roads[p];
        let mut net = mine;
        let mut e = own;
        while e != 0 { let i = e.trailing_zeros() as usize; e &= e - 1; let [a, b] = self.t.edge_nodes[i]; net |= 1 << a | 1 << b; }
        net &= !enemy;
        let mut cand = 0u128;
        let mut x = net;
        while x != 0 { let n = x.trailing_zeros() as usize; x &= x - 1; cand |= self.t.edge_nbr[n]; }
        cand &= !self.s.all_roads;
        let base = self.s.road_len[p];
        let (mut best, mut bs) = (NONE, 0i32);
        while cand != 0 {
            let i = cand.trailing_zeros() as usize; cand &= cand - 1;
            let l = self.len_with(p, i);
            if l > base {
                let mut free = 0;
                for &n in &self.t.edge_nodes[i] {
                    if net >> n & 1 == 0 && enemy >> n & 1 == 0 { free += (self.t.edge_nbr[n as usize] & !self.s.all_roads).count_ones() as i32; }
                }
                let v = l as i32 * 8 + free;
                if v > bs { bs = v; best = i as u8; }
            }
        }
        best
    }

    // ---------- policy ----------
    #[inline(always)]
    fn inv(&self, p: usize) -> [f32; 5] {
        let mut o = [0f32; 5];
        let a = self.rules.accept * 0.35;
        for i in 0..5 { let r = 1.0 / self.s.ratio[p][i] as f32; o[i] = r + (1.0 - r) * a; }
        o
    }

    fn army_need(&self, p: usize) -> u8 {
        let s = &self.s;
        if s.army_own == p as u8 { return 0; }
        let t = if s.army_own == NONE { 3 } else { s.knights[s.army_own as usize] + 1 };
        t.saturating_sub(s.knights[p] + s.dev[p][KNIGHT])
    }

    fn road_need(&self, p: usize) -> u8 {
        let s = &self.s;
        if s.road_own == p as u8 { return 0; }
        let t = if s.road_own == NONE { 5 } else { s.road_len[s.road_own as usize] + 1 };
        t.saturating_sub(s.road_len[p])
    }

    /// Turns a goal into a priced target, or None if it can no longer be done.
    fn price(&mut self, p: usize, g: Goal) -> Option<Target> {
        let mut cost;
        let (mut dist, mut edge) = (0, NONE);
        match g {
            Goal::City(n) => { if self.s.sett[p] >> n & 1 == 0 || self.s.city[p].count_ones() >= 4 { return None; } cost = CITY; }
            Goal::Settle(n) => {
                if self.s.sett[p].count_ones() >= 5 { return None; }
                self.build_reach(p);
                let r = &self.reach[p];
                let k = r.node[..r.n as usize].iter().position(|x| *x == n)?;
                dist = r.dist[k]; edge = r.first[k];
                if self.s.roads[p].count_ones() + dist as u32 > 15 { return None; }
                cost = SETTLE; cost[0] += dist; cost[1] += dist;
            }
            Goal::Road => {
                dist = self.road_need(p);
                if dist == 0 || self.s.roads[p].count_ones() + dist as u32 > 15 { return None; }
                cost = [dist, dist, 0, 0, 0];
            }
            Goal::Army => { if self.army_need(p) == 0 || self.s.deck_n == 0 { return None; } cost = DEV; }
            Goal::Dev => { if self.s.deck_n == 0 { return None; } cost = DEV; }
        }
        Some(Target { goal: g, dist, edge, cost, score: 1e9 })
    }

    #[inline(always)]
    fn prod_value(&self, p: usize, n: usize, st: &Style) -> f32 {
        const RW: [f32; 5] = [1.0 / 36.0, 1.0 / 36.0, 0.8 / 36.0, 1.15 / 36.0, 1.15 / 36.0];
        let r = &self.s.rate[p];
        let mut v = 0.0;
        for i in 0..5 { let w = RW[i] * (1.0 + st.divers * 0.3 / (0.3 + r[i])); v += self.b.node_cnt[n][i] as f32 * w; }
        v
    }

    fn choose(&mut self, p: usize, skip: u8) -> Option<Target> {
        let inv = self.inv(p);
        if p == self.hero {
            while self.plan_i < self.plan.len() {
                let g = self.plan[self.plan_i];
                if let Some(t) = self.price(p, g) { return Some(t); }
                self.plan_i += 1; // finished or no longer possible
            }
        }
        let st = self.style[p];
        self.build_reach(p);
        let s = &self.s;
        let np = s.np as usize;
        let vp = self.vp(p);
        let goal = self.rules.vp_to_win;
        let mut lead = 0;
        for q in 0..np { lead = lead.max(self.vis(q)); }
        let horizon = ((goal as f32 - lead as f32) / 7.0).clamp(0.1, 1.0);
        let (hand, rate) = (s.hand[p], s.rate[p]);
        let mut best: Option<Target> = None;
        let consider = |t: Target, best: &mut Option<Target>| if best.map_or(true, |b| t.score > b.score) { *best = Some(t) };
        let winmul = |d: u8| if vp + d >= goal { st.win } else { 1.0 };
        // cities
        if s.city[p].count_ones() < 4 && s.sett[p] != 0 {
            let e = eta(&hand, &CITY, &rate, &inv);
            let (mut bv, mut bn) = (-1f32, 0);
            let mut x = s.sett[p];
            while x != 0 { let n = x.trailing_zeros() as usize; x &= x - 1; let v = self.prod_value(p, n, &st); if v > bv { bv = v; bn = n; } }
            let v = st.city * (1.0 + st.prod * horizon * bv) * winmul(1);
            consider(Target { goal: Goal::City(bn as u8), dist: 0, edge: NONE, cost: CITY, score: v / (e + st.t0) }, &mut best);
        }
        // settlements: best corner at each road distance, then compare distances
        if s.sett[p].count_ones() < 5 {
            let r = &self.reach[p];
            let nr = s.roads[p].count_ones() as u8;
            let hp = st.prod * horizon;
            for d in 0..4u8 {
                if nr + d > 15 { continue; }
                let (mut bv, mut bk) = (-1f32, 99);
                for k in 0..r.n as usize {
                    if r.dist[k] != d { continue; }
                    let n = r.node[k] as usize;
                    let port = match self.b.port[n] { 0 => 0.0, 6 => if s.ratio[p][0] == 4 { st.port * 0.6 } else { 0.0 }, q => if s.ratio[p][q as usize - 1] > 2 { st.port * (0.3 + rate[q as usize - 1]) } else { 0.0 } };
                    let v = hp * self.prod_value(p, n, &st) + port;
                    if v > bv { bv = v; bk = k; }
                }
                if bk == 99 { continue; }
                let mut c = SETTLE; c[0] += d; c[1] += d;
                let e = eta(&hand, &c, &rate, &inv);
                let risk = 1.0 - 0.12 * d as f32;
                let v = st.settle * (1.0 + bv) * winmul(1) * risk;
                consider(Target { goal: Goal::Settle(r.node[bk]), dist: d, edge: r.first[bk], cost: c, score: v / (e + st.t0) }, &mut best);
            }
        }
        // development card
        if s.deck_n > 0 && skip & 1 == 0 {
            let e = eta(&hand, &DEV, &rate, &inv);
            let mut v = st.dev + 0.2 * winmul(1);
            let k = self.army_need(p);
            if k > 0 && k <= 3 { v += st.army * 2.0 * winmul(2) * 0.56 / k as f32; }
            consider(Target { goal: Goal::Dev, dist: 0, edge: NONE, cost: DEV, score: v / (e + st.t0) }, &mut best);
        }
        // longest road
        let k = self.road_need(p);
        if k > 0 && k <= 4 && skip & 2 == 0 && s.roads[p].count_ones() as u8 + k <= 15 {
            let c = [k, k, 0, 0, 0];
            let e = eta(&hand, &c, &rate, &inv);
            let swing = if s.road_own != NONE { 1.25 } else { 1.0 };
            let v = st.road * 2.0 * winmul(2) * swing;
            consider(Target { goal: Goal::Road, dist: k, edge: NONE, cost: c, score: v / (e + st.t0) }, &mut best);
        }
        best
    }

    fn move_robber(&mut self, p: usize) {
        let np = self.s.np as usize;
        let mut thr = [0f32; 4];
        for q in 0..np { let v = self.vis(q) as f32; thr[q] = v * v.sqrt(); }
        let (mut best, mut bh, mut bv) = (f32::MIN, 0, NONE);
        for h in 0..NH {
            if h as u8 == self.s.robber { continue; }
            let pip = PIPS[self.b.num[h] as usize] as f32;
            let mut v = 0.0;
            let mut touch = 0u8;
            for q in 0..np {
                let mut m = 0;
                for &n in &self.t.hex_nodes[h] { m += (self.s.sett[q] >> n & 1) + 2 * (self.s.city[q] >> n & 1); }
                if m == 0 { continue; }
                if q == p { v -= 60.0 * m as f32 * pip.max(0.5); } else { v += m as f32 * pip * thr[q]; touch |= 1 << q; }
            }
            let (mut vv, mut vq) = (0.0, NONE);
            for q in 0..np {
                if touch >> q & 1 == 1 { let c = total(&self.s.hand[q]); if c > 0 { let w = 3.0 + 1.5 * self.vis(q) as f32 + c.min(4) as f32; if w > vv { vv = w; vq = q as u8; } } }
            }
            let v = v + vv + self.rng.f() * 2.0;
            if v > best { best = v; bh = h; bv = vq; }
        }
        self.rob(p, bh, bv);
    }
    pub fn rob(&mut self, p: usize, h: usize, victim: u8) {
        self.s.robber = h as u8;
        for q in 0..self.s.np as usize { self.refresh(q); }
        if victim != NONE {
            let v = victim as usize;
            let c = total(&self.s.hand[v]);
            if c > 0 {
                let mut k = self.rng.below(c) as u8;
                for i in 0..5 { if k < self.s.hand[v][i] { self.s.hand[v][i] -= 1; self.s.hand[p][i] += 1; break; } k -= self.s.hand[v][i]; }
            }
        }
    }

    fn discard(&mut self, p: usize) {
        let mut k = total(&self.s.hand[p]) / 2;
        while k > 0 {
            let (mut b, mut bi) = (i32::MIN, 0);
            for i in 0..5 { if self.s.hand[p][i] > 0 { let v = (self.s.hand[p][i] as i32 - self.s.want[p][i] as i32) * 4 + self.rng.below(3) as i32; if v > b { b = v; bi = i; } } }
            self.s.hand[p][bi] -= 1; self.s.bank[bi] += 1; k -= 1;
        }
    }

    pub fn produce(&mut self, r: usize) {
        let np = self.s.np as usize;
        let mut g = [[0u8; 5]; 4];
        let mut any = false;
        for &h in &self.b.by_roll[r] {
            if h == NONE { break; }
            if h == self.s.robber { continue; }
            let k = self.b.res[h as usize] as usize;
            for &n in &self.t.hex_nodes[h as usize] {
                if self.s.occ >> n & 1 == 0 { continue; }
                for p in 0..np { g[p][k] += (self.s.sett[p] >> n & 1) as u8 + 2 * (self.s.city[p] >> n & 1) as u8; }
                any = true;
            }
        }
        if !any { return; }
        for k in 0..5 {
            let mut sum = 0; let mut who = 0;
            for p in 0..np { sum += g[p][k]; if g[p][k] > 0 { who += 1; } }
            if sum == 0 { continue; }
            if sum > self.s.bank[k] {
                if who > 1 { continue; }
                for p in 0..np { g[p][k] = g[p][k].min(self.s.bank[k]); }
            }
            for p in 0..np { self.s.hand[p][k] += g[p][k]; self.s.bank[k] -= g[p][k]; self.gained[p][k] += g[p][k] as u16; }
        }
    }

    fn play_knight(&mut self, p: usize) {
        self.s.dev[p][KNIGHT] -= 1;
        self.s.knights[p] += 1;
        self.s.dev_used = true;
        let k = self.s.knights[p];
        if k >= 3 && self.s.army_own != p as u8 && (self.s.army_own == NONE || k > self.s.knights[self.s.army_own as usize]) { self.s.army_own = p as u8; }
        self.move_robber(p);
    }

    /// Swap surplus cards with another player when it suits both.
    fn player_trade(&mut self, p: usize, cost: &[u8; 5]) -> bool {
        let np = self.s.np as usize;
        let myvp = self.vis(p);
        if myvp + 2 > self.rules.vp_to_win { return false; }
        for m in 0..5 {
            if self.s.hand[p][m] >= cost[m] { continue; }
            let start = self.rng.below(np as u32) as usize;
            for j in 0..np {
                let q = (start + j) % np;
                if q == p || self.s.hand[q][m] == 0 || self.vis(q) + 2 > self.rules.vp_to_win { continue; }
                let spare = self.s.hand[q][m] > self.s.want[q][m];
                // offer what they need most, else what we have most of
                let (mut g, mut gv) = (9, 0i32);
                for i in 0..5 {
                    if i == m { continue; }
                    let sp = self.s.hand[p][i] as i32 - cost[i] as i32;
                    if sp <= 0 { continue; }
                    let v = sp + if self.s.want[q][i] > self.s.hand[q][i] { 10 } else { 0 };
                    if v > gv { gv = v; g = i; }
                }
                if g == 9 { continue; }
                let useful = gv > 10;
                let mut pr = if spare && useful { 1.0 } else if spare { 0.35 } else if useful { 0.15 } else { 0.0 };
                if myvp >= 7 { pr *= 0.4; }
                if self.rng.f() < pr * self.rules.accept {
                    self.s.hand[p][g] -= 1; self.s.hand[q][g] += 1;
                    self.s.hand[q][m] -= 1; self.s.hand[p][m] += 1;
                    self.trades += 1;
                    return true;
                }
            }
        }
        false
    }

    /// Bank and port trades that complete `cost` exactly now. Does nothing if they cannot.
    fn bank_trade(&mut self, p: usize, cost: &[u8; 5], partial: bool) -> bool {
        let mut h = self.s.hand[p];
        let mut bank = self.s.bank;
        let ratio = self.s.ratio[p];
        let mut done = false;
        for m in 0..5 {
            while h[m] < cost[m] {
                let (mut g, mut gv) = (9, i32::MIN);
                for i in 0..5 {
                    if i == m { continue; }
                    let left = h[i] as i32 - cost[i] as i32 - ratio[i] as i32;
                    if left >= 0 { let v = left - 3 * ratio[i] as i32; if v > gv { gv = v; g = i; } }
                }
                if g == 9 || bank[m] == 0 { if partial { break; } return false; }
                h[g] -= ratio[g]; bank[g] += ratio[g]; h[m] += 1; bank[m] -= 1; done = true;
            }
        }
        self.s.hand[p] = h; self.s.bank = bank;
        done
    }

    /// Executes one step toward the target if affordable. Returns true if something was built.
    fn act(&mut self, p: usize, t: &Target) -> bool {
        let h = self.s.hand[p];
        match t.goal {
            Goal::City(n) => if has(&h, &CITY) { self.pay(p, &CITY); self.put_city(p, n as usize); return true; },
            Goal::Settle(n) => {
                if t.dist == 0 { if has(&h, &SETTLE) { self.pay(p, &SETTLE); self.put_settle(p, n as usize); return true; } }
                else if has(&h, &ROAD) { self.pay(p, &ROAD); self.put_road(p, t.edge as usize); return true; }
            }
            Goal::Road => if has(&h, &ROAD) {
                let e = self.best_extension(p);
                if e != NONE { self.pay(p, &ROAD); self.put_road(p, e as usize); return true; }
            },
            Goal::Army | Goal::Dev => if has(&h, &DEV) && self.s.deck_n > 0 {
                self.pay(p, &DEV);
                let k = self.deck.below(self.s.deck_n as u32) as usize;
                self.s.deck_n -= 1;
                self.s.deck.swap(k, self.s.deck_n as usize);
                let c = self.s.deck[self.s.deck_n as usize] as usize;
                self.s.dev[p][c] += 1;
                self.s.fresh[c] += 1;
                return true;
            },
        }
        false
    }

    fn play_dev(&mut self, p: usize, t: &Target) -> bool {
        if self.s.dev_used { return false; }
        let ready = |s: &State, c: usize| s.dev[p][c] > s.fresh[c];
        if ready(&self.s, RB) && self.s.roads[p].count_ones() <= 13 && (t.dist > 0 || self.road_need(p) <= 2) {
            self.s.dev[p][RB] -= 1; self.s.dev_used = true;
            for _ in 0..2 {
                let mut e = NONE;
                if let Goal::Settle(n) = t.goal {
                    self.build_reach(p);
                    let r = &self.reach[p];
                    if let Some(k) = r.node[..r.n as usize].iter().position(|x| *x == n) { if r.dist[k] > 0 { e = r.first[k]; } }
                }
                if e == NONE { e = self.best_extension(p); }
                if e != NONE { self.put_road(p, e as usize); }
            }
            return true;
        }
        let h = self.s.hand[p];
        let miss: u32 = (0..5).map(|i| t.cost[i].saturating_sub(h[i]) as u32).sum();
        if ready(&self.s, YOP) && miss > 0 && miss <= 2 {
            self.s.dev[p][YOP] -= 1; self.s.dev_used = true;
            let mut k = 2;
            for i in 0..5 { while k > 0 && self.s.hand[p][i] < t.cost[i] && self.s.bank[i] > 0 { self.s.hand[p][i] += 1; self.s.bank[i] -= 1; k -= 1; } }
            for i in [4, 3, 0, 1, 2] { if k > 0 && self.s.bank[i] > 0 { self.s.hand[p][i] += 1; self.s.bank[i] -= 1; k -= 1; } }
            return true;
        }
        if ready(&self.s, MONO) && miss > 0 {
            let np = self.s.np as usize;
            let (mut bi, mut bc) = (9, 1);
            for i in 0..5 { if h[i] < t.cost[i] { let c: u8 = (0..np).filter(|q| *q != p).map(|q| self.s.hand[q][i]).sum(); if c > bc { bc = c; bi = i; } } }
            if bi < 9 {
                self.s.dev[p][MONO] -= 1; self.s.dev_used = true;
                for q in 0..np { if q != p { let c = self.s.hand[q][bi]; self.s.hand[q][bi] = 0; self.s.hand[p][bi] += c; } }
                return true;
            }
        }
        false
    }

    /// One full turn. `rolled` = the dice were already thrown this turn.
    pub fn turn(&mut self, p: usize, rolled: bool) -> bool {
        let np = self.s.np as usize;
        self.s.fresh = [0; 5];
        self.s.dev_used = false;
        if !rolled {
            if self.s.dev[p][KNIGHT] > 0 { self.play_knight(p); if self.won(p) { return true; } }
            let r = self.dice.dice();
            if r == 7 {
                for q in 0..np { if total(&self.s.hand[q]) > 7 { self.discard(q); } }
                self.move_robber(p);
            } else { self.produce(r); }
        }
        let mut trades = 0;
        let mut skip = 0u8;
        let mut guard = 0;
        loop {
            guard += 1;
            if guard > 24 { break; }
            let before = self.plan_i;
            let Some(mut t) = self.choose(p, skip) else { break };
            if p == self.hero { for k in before..self.plan_i { self.plan_done[k.min(11)] = self.round; } }
            self.s.want[p] = t.cost;
            if self.play_dev(p, &t) { if self.won(p) { return true; } continue; }
            if self.act(p, &t) { if self.won(p) { return true; } continue; }
            // road goal that cannot be extended any more
            if t.goal == Goal::Road && has(&self.s.hand[p], &ROAD) { if p == self.hero && self.plan_i < self.plan.len() { self.plan_i += 1; } skip |= 2; continue; }
            if t.goal == Goal::Road || t.dist > 0 { t.cost = if has(&self.s.hand[p], &ROAD) { t.cost } else { ROAD }; }
            if self.bank_trade(p, &t.cost, false) { continue; }
            if trades < 2 && self.player_trade(p, &t.cost) { trades += 1; continue; }
            // spend true surplus without delaying the main target
            let mut spare = self.s.hand[p];
            for i in 0..5 { spare[i] = spare[i].saturating_sub(t.cost[i]); }
            if has(&spare, &CITY) && self.s.sett[p] != 0 && self.s.city[p].count_ones() < 4 {
                let st = self.style[p];
                let (mut b, mut bn) = (f32::MIN, 0);
                let mut x = self.s.sett[p];
                while x != 0 { let n = x.trailing_zeros() as usize; x &= x - 1; let v = self.prod_value(p, n, &st); if v > b { b = v; bn = n; } }
                self.pay(p, &CITY); self.put_city(p, bn); if self.won(p) { return true; } continue;
            }
            let dev = Target { goal: Goal::Dev, dist: 0, edge: NONE, cost: DEV, score: 0.0 };
            if has(&spare, &DEV) && self.act(p, &dev) { if self.won(p) { return true; } continue; }
            if total(&self.s.hand[p]) > 7 {
                if self.bank_trade(p, &t.cost, true) { continue; }
                if self.act(p, &dev) { if self.won(p) { return true; } continue; }
            }
            break;
        }
        let _ = trades;
        self.won(p)
    }

    /// Snake-draft opening for an empty board. `force` fixes the hero's first settlement.
    pub fn draft(&mut self, first: usize, force: &[u8]) {
        let np = self.s.np as usize;
        let mut hk = 0;
        for i in 0..2 * np {
            let k = if i < np { i } else { 2 * np - 1 - i };
            let p = (first + k) % np;
            let st = self.style[p];
            let mut n = NONE;
            if p == self.hero && hk < force.len() && self.s.blocked >> force[hk] & 1 == 0 { n = force[hk]; }
            if p == self.hero { hk += 1; }
            if n == NONE {
                let mut b = f32::MIN;
                for m in 0..NN {
                    if self.s.blocked >> m & 1 == 1 { continue; }
                    let port = if self.b.port[m] != 0 { 0.04 * st.port } else { 0.0 };
                    let v = self.prod_value(p, m, &st) + port + self.rng.f() * 0.03;
                    if v > b { b = v; n = m as u8; }
                }
            }
            let n = n as usize;
            self.put_settle(p, n);
            // road toward the best open corner two steps away
            let (mut b, mut be) = (f32::MIN, NONE);
            for k in 0..self.t.node_deg[n] as usize {
                let (m, e) = (self.t.node_adj[n][k] as usize, self.t.node_edge[n][k]);
                if self.s.all_roads >> e & 1 == 1 { continue; }
                let mut v = 0f32;
                for j in 0..self.t.node_deg[m] as usize {
                    let x = self.t.node_adj[m][j] as usize;
                    if x != n && self.s.blocked >> x & 1 == 0 { v = v.max(self.b.node_pips[x] as f32); }
                }
                v += self.rng.f();
                if v > b { b = v; be = e; }
            }
            if be != NONE { self.put_road(p, be as usize); }
            if i >= np { for &h in &self.t.node_hex[n] { if h != NONE && self.b.res[h as usize] < 5 { let r = self.b.res[h as usize] as usize; self.s.hand[p][r] += 1; self.s.bank[r] -= 1; } } }
        }
    }

    // ---------- self-test ----------
    pub fn check(&self) {
        let s = &self.s;
        let np = s.np as usize;
        for i in 0..5 { let h: u32 = (0..np).map(|p| s.hand[p][i] as u32).sum(); assert_eq!(h + s.bank[i] as u32, 19, "card conservation"); }
        let mut occ = 0;
        for p in 0..np { assert_eq!(s.sett[p] & s.city[p], 0); assert_eq!(occ & (s.sett[p] | s.city[p]), 0); occ |= s.sett[p] | s.city[p];
            assert!(s.sett[p].count_ones() <= 5 && s.city[p].count_ones() <= 4 && s.roads[p].count_ones() <= 15, "piece limits");
            // independent brute-force longest road: try every edge order from every node
            fn walk(t: &Topo, own: &mut Vec<usize>, used: &mut Vec<bool>, n: u8, enemy: u64, first: bool) -> u8 {
                if !first && enemy >> n & 1 == 1 { return 0; }
                let mut b = 0;
                for k in 0..own.len() { if used[k] { continue; } let [x, y] = t.edge_nodes[own[k]]; let m = if x == n { y } else if y == n { x } else { continue };
                    used[k] = true; b = b.max(1 + walk(t, own, used, m, enemy, false)); used[k] = false; }
                b
            }
            let mut own: Vec<usize> = (0..NE).filter(|e| s.roads[p] >> e & 1 == 1).collect();
            let mut used = vec![false; own.len()];
            let enemy = s.occ & !(s.sett[p] | s.city[p]);
            let l = (0..NN as u8).map(|n| walk(self.t, &mut own, &mut used, n, enemy, true)).max().unwrap();
            assert_eq!(l, s.road_len[p], "longest road");
        }
        assert_eq!(occ, s.occ);
        let d: u32 = (0..np).map(|p| s.dev[p].iter().map(|x| *x as u32).sum::<u32>() + s.knights[p] as u32).sum();
        assert!(d + s.deck_n as u32 <= 25);
        if s.road_own != NONE { assert!(s.road_len[s.road_own as usize] >= 5 && s.road_len[..np].iter().all(|x| *x <= s.road_len[s.road_own as usize])); }
        if s.army_own != NONE { assert!(s.knights[s.army_own as usize] >= 3 && s.knights[..np].iter().all(|x| *x <= s.knights[s.army_own as usize])); }
    }
}
