//! Game state, rules and the bot policy. No heap allocation anywhere in the hot loop.
//!
//! Layout: everything a turn touches is packed into a few cache lines of `State`. Card sets are one
//! u64 each, pieces are bitboards, and anything derived (rates, site values, reach) is cached and
//! rebuilt only when a change can actually affect it.
use crate::board::*;
use crate::mind::*;
use crate::rng::Rng;
use crate::simd::*;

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
const C_ROAD: Cards = Cards::new(ROAD);
const C_SETTLE: Cards = Cards::new(SETTLE);
const C_CITY: Cards = Cards::new(CITY);
const C_DEV: Cards = Cards::new(DEV);

// Option lanes scored together: 0 city, 1-4 settlement at road distance 0-3, 5 dev card, 6 longest road.
const L_DEV: usize = 5;
const L_ROAD: usize = 6;
const fn need_table(k: usize) -> [F8; 5] {
    let mut o = [F8([0.0; 8]); 5];
    let mut r = 0;
    while r < 5 {
        o[r].0[0] = CITY[r] as f32;
        let mut d = 0;
        while d < 4 { o[r].0[1 + d] = SETTLE[r] as f32 + if r < 2 { d as f32 } else { 0.0 }; d += 1; }
        o[r].0[L_DEV] = DEV[r] as f32;
        o[r].0[L_ROAD] = if r < 2 { k as f32 } else { 0.0 };
        r += 1;
    }
    o
}
static NEED: [[F8; 5]; 5] = [need_table(0), need_table(1), need_table(2), need_table(3), need_table(4)];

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

/// The primary state. Fields are ordered by how often a turn touches them.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct State {
    pub sett: [u64; 4],
    pub city: [u64; 4],
    pub hand: [Cards; 4],
    pub want: [Cards; 4],
    pub dev: [Cards; 4],
    pub bank: Cards,
    pub fresh: Cards,
    pub occ: u64,
    pub blocked: u64,
    pub roads: [u128; 4],
    pub all_roads: u128,
    pub knights: [u8; 4],
    pub road_len: [u8; 4],
    pub road_own: u8,
    pub army_own: u8,
    pub robber: u8,
    pub np: u8,
    pub deck_n: u8,
    pub dev_used: bool,
    pub deck: [u8; 25],
}

#[derive(Clone, Copy)]
#[repr(align(32))]
struct Hexes([f32; 24]);

/// Everything derived from `State`, per player.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Derived {
    rate: F8,
    inv: F8,
    /// value of one more building on each corner, given what the player already produces
    val: [f32; 64],
    /// corners first reached at each road distance
    level: [u64; 5],
    visited: u64,
    /// best site per road distance: value and corner
    site_v: [f32; 4],
    site_n: [u8; 4],
    city_v: f32,
    city_n: u8,
    /// leading score the site values were computed for (255 = stale)
    site_key: u8,
    city_ok: bool,
    val_ok: bool,
    reach_ok: bool,
    /// the road network may contain a loop
    looped: bool,
    ports: u8,
    pts: u8,
    pips: Cards,
    ratio: Cards,
    /// buildings on each hex, cities counted twice
    on: Hexes,
}
const D0: Derived = Derived { rate: F8::ZERO, inv: F8::ZERO, val: [0.0; 64], level: [0; 5], visited: 0, site_v: [0.0; 4], site_n: [NONE; 4], city_v: 0.0, city_n: 0,
    site_key: NONE, city_ok: false, val_ok: false, reach_ok: false, looped: false, ports: 0, pts: 0, pips: Cards(0), ratio: Cards::new([4; 5]), on: Hexes([0.0; 24]) };

#[derive(Clone, Copy)]
struct Target { goal: Goal, dist: u8, cost: Cards }

#[derive(Clone, Copy)]
#[repr(align(32))]
struct Gain([u64; 4]);

#[derive(Clone, Copy)]
pub struct Sim<'a> {
    pub s: State,
    /// cards every player collects for each roll, ignoring the robber
    gain: [Gain; 13],
    d: [Derived; 4],
    pub t: &'a Topo,
    pub b: &'a Board,
    pub dice: Rng,
    pub rng: Rng,
    pub deck: Rng,
    /// scripted goals for one player, followed in order, then free play
    pub plan: &'a [Goal],
    pub hero: usize,
    pub plan_i: usize,
    pub rules: Rules,
    pub style: [Style; 4],
    pub mind: [Mind; 4],
    /// what each player believes the others hold
    pub bel: Beliefs,
    /// grudge[p][q]: how annoyed p is with q
    grudge: [[f32; 4]; 4],
    /// this turn's misjudgement of each kind of option
    whim: F8,
    blur: &'static [[f32; 64]; 64],
    pub plan_done: [u8; 12],
    pub round: u8,
    /// also count collected cards (reports and self-test only)
    pub track: bool,
    pub gained: [[u16; 5]; 4],
    pub trades: u16,
    /// the coming turn is already under way (its cards bought, offers made and dev card played still count)
    pub resume: bool,
    /// do not open the coming turn with a knight
    pub hold: bool,
    pub offers: u8,
    /// record the first thing the policy does (see `policy_move`)
    pub tracing: bool,
    pub trace: Option<Move>,
}

/// One concrete thing a player can do. Used to try out moves and to follow a real game.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Move {
    Roll,
    End,
    Settle(u8),
    City(u8),
    Road(u8),
    Buy,
    /// give n of the first card to the bank for one of the second
    Bank(u8, u8, u8),
    /// ask the table for the first card, giving n of the second
    Offer(u8, u8, u8),
    /// swap with this player: cards given, cards received
    Deal(u8, Cards, Cards),
    /// hex and victim (255 = nobody)
    Knight(u8, u8),
    Robber(u8, u8),
    Roads(u8, u8),
    Plenty(u8, u8),
    Monopoly(u8),
    Discard(Cards),
}

/// All corners joined to `f` by a side in `e` (see the id scheme in board.rs): four shifts, whole board at once.
#[inline(always)]
fn step(f: u64, e: u128) -> u64 {
    let (along, across) = (e as u64, (e >> 64) as u64);
    (f & along) << 1 | f >> 1 & along | (f & across) << 11 | f >> 11 & across
}
/// Corners touched by any side in `e`.
#[inline(always)]
fn ends(e: u128) -> u64 {
    let (along, across) = (e as u64, (e >> 64) as u64);
    along | along << 1 | across | across << 11
}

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

impl<'a> Sim<'a> {
    pub fn new(t: &'a Topo, b: &'a Board, rules: Rules, style: [Style; 4], s: State, seed: u64, hero: usize, plan: &'a [Goal]) -> Sim<'a> {
        let mut m = Sim { s, gain: [Gain([0; 4]); 13], d: [D0; 4], t, b, dice: Rng(0), rng: Rng(0), deck: Rng(0), plan, hero, plan_i: 0, rules, style,
            mind: [SHARP; 4], bel: Beliefs::NONE, grudge: [[0.0; 4]; 4], whim: F8([1.0; 8]), blur: blur(),
            plan_done: [NONE; 12], round: 0, track: false, gained: [[0; 5]; 4], trades: 0, resume: false, hold: false, offers: 0, tracing: false, trace: None };
        m.seed(seed);
        m.rebuild();
        m
    }
    /// Seats a person at place `q`.
    pub fn sit(&mut self, q: usize, who: &Persona) {
        self.mind[q] = who.mind;
        self.style[q] = who.style;
        let d = &mut self.d[q];
        d.val_ok = false; d.city_ok = false; d.site_key = NONE;
    }
    /// First impressions when joining a game in progress: known hands are known, the rest is a guess from the board.
    pub fn first_look(&mut self, known: impl Fn(usize, usize) -> bool) {
        for o in 0..self.s.np as usize { for q in 0..self.s.np as usize {
            self.bel.0[o][q] = if o == q || known(o, q) { self.s.hand[q].floats() } else { Beliefs::guess(&self.d[q].rate, self.s.hand[q].total()) };
        } }
    }
    #[inline(always)]
    pub fn seed(&mut self, seed: u64) { self.dice = Rng::new(seed, 1); self.rng = Rng::new(seed, 2); self.deck = Rng::new(seed, 4); }

    /// Recomputes everything derived from the primary state and warms the caches, so that games can start from a plain copy.
    pub fn rebuild(&mut self) {
        self.gain = [Gain([0; 4]); 13];
        for p in 0..self.s.np as usize {
            self.d[p] = D0;
            for (set, m) in [(self.s.sett[p], 1), (self.s.city[p], 2)] { let mut x = set; while x != 0 { let n = x.trailing_zeros() as usize; x &= x - 1; self.collect(p, n, m); } }
            let own = self.s.roads[p];
            let (mut left, mut groups) = (ends(own), 0);
            while left != 0 { groups += 1; let mut front = left & left.wrapping_neg(); while front != 0 { left &= !front; front = step(front, own) & left; } }
            self.d[p].looped = own.count_ones() + groups > ends(own).count_ones();
            self.d[p].pts = self.s.sett[p].count_ones() as u8 + 2 * self.s.city[p].count_ones() as u8 + 2 * (self.s.road_own == p as u8) as u8 + 2 * (self.s.army_own == p as u8) as u8;
        }
        for p in 0..self.s.np as usize { self.refresh(p); self.build_reach(p); self.values(p); }
    }

    // ---------- scoring ----------
    #[inline(always)]
    pub fn vis(&self, p: usize) -> u8 { self.d[p].pts }
    #[inline(always)]
    pub fn vp(&self, p: usize) -> u8 { self.d[p].pts + self.s.dev[p].get(VPC) }
    #[inline(always)]
    fn note(&mut self, m: Move) { if self.tracing && self.trace.is_none() { self.trace = Some(m); } }
    #[inline(always)]
    fn won(&self, p: usize) -> bool { self.vp(p) >= self.rules.vp_to_win }
    pub fn rate(&self, p: usize) -> [f32; 5] { let r = &self.d[p].rate.0; [r[0], r[1], r[2], r[3], r[4]] }
    pub fn ratio(&self, p: usize) -> [u8; 5] { self.d[p].ratio.arr() }

    // ---------- bookkeeping ----------
    /// Adds a building's income (m = 1 for a settlement or for upgrading one, 2 for a whole city).
    #[inline(always)]
    fn collect(&mut self, p: usize, n: usize, m: u64) {
        self.d[p].pips.0 += self.b.node_cards[n].0 * m;
        for &h in &self.t.node_hex[n] {
            if h != NONE { self.d[p].on.0[h as usize] += m as f32; }
            if h != NONE && self.b.res[h as usize] < 5 { self.gain[self.b.num[h as usize] as usize].0[p] += m << (8 * self.b.res[h as usize]); }
        }
        let port = self.b.port[n];
        if port != 0 && self.d[p].ports >> port & 1 == 0 {
            let d = &mut self.d[p];
            d.ports |= 1 << port;
            let mut r = if d.ports >> 6 & 1 == 1 { [3u8; 5] } else { [4u8; 5] };
            for k in 0..5 { if d.ports >> (k + 1) & 1 == 1 { r[k] = 2; } }
            d.ratio = Cards::new(r);
        }
    }

    /// Buildings of `p` on hex `h`, cities counted twice.
    #[inline(always)]
    fn on_hex(&self, p: usize, h: usize) -> u32 { self.d[p].on.0[h] as u32 }

    /// Income per round and trade rates. The robber is temporary, so a blocked hex still counts for 40%.
    fn refresh(&mut self, p: usize) {
        let h = self.s.robber as usize;
        let mut blk = Cards(0);
        if self.b.res[h] < 5 { blk.add(self.b.res[h] as usize, PIPS[self.b.num[h] as usize] * self.on_hex(p, h) as u8); }
        let k = self.s.np as f32 / 36.0;
        let a = self.rules.accept * 0.35;
        let d = &mut self.d[p];
        let (pi, bl, ra) = (d.pips.0.to_le_bytes(), blk.0.to_le_bytes(), d.ratio.0.to_le_bytes());
        for i in 0..8 { d.rate.0[i] = (pi[i] as f32 - 0.6 * bl[i] as f32) * k; }
        for i in 0..5 { let r = 1.0 / ra[i] as f32; d.inv.0[i] = r + (1.0 - r) * a; }
        d.val_ok = false;
        d.city_ok = false;
        d.site_key = NONE;
    }

    /// Value of every corner for `p`, all 54 at once.
    fn values(&mut self, p: usize) {
        const RW: [f32; 5] = [1.0 / 36.0, 1.0 / 36.0, 0.8 / 36.0, 1.15 / 36.0, 1.15 / 36.0];
        let st = self.style[p].divers;
        let d = &mut self.d[p];
        if d.val_ok { return; }
        d.val_ok = true;
        let mut v = [0f32; 64];
        for i in 0..5 {
            let w = RW[i] * (1.0 + st * 0.3 / (0.3 + d.rate.0[i]));
            let c = &self.b.cnt_soa[i];
            for n in 0..64 { v[n] += c[n] * w; }
        }
        let m = &self.mind[p];
        if m.slip > 0.0 { let k = 0.4 * m.slip; let b = &self.blur[m.eye as usize & 63]; for n in 0..64 { v[n] *= 1.0 + k * b[n]; } }
        d.val = v;
    }

    pub fn longest(&self, p: usize) -> u8 { self.longest_of(self.s.roads[p], self.s.occ & !(self.s.sett[p] | self.s.city[p])) }
    fn longest_of(&self, own: u128, enemy: u64) -> u8 {
        if own == 0 { return 0; }
        let nodes = ends(own);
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

    /// Longest trail from `n` over `own`. Road networks are nearly always trees, where this is just the depth
    /// of a breadth-first walk done with shifts; the recursive search is only for networks containing a loop.
    #[inline(always)]
    fn depth(&self, looped: bool, own: u128, enemy: u64, n: usize) -> u8 {
        if enemy >> n & 1 == 1 { return 0; }
        if looped { return go(self.t, own, enemy, n); }
        let (mut seen, mut front, mut d) = (1u64 << n, 1u64 << n, 0);
        loop {
            let next = step(front, own) & !seen;
            if next == 0 { return d; }
            d += 1;
            seen |= next;
            front = next & !enemy;
        }
    }
    /// Are the two ends of `e` already joined by `own`? Corners in `stop` cannot be passed.
    #[inline(always)]
    fn joined(&self, own: u128, stop: u64, a: usize, b: usize) -> bool {
        let (mut seen, mut front) = (1u64 << a, 1u64 << a);
        while front != 0 { front = step(front & !stop, own) & !seen; seen |= front; if seen >> b & 1 == 1 { return true; } }
        false
    }

    /// Road length after adding edge `e` (not yet in the set). Only trails through `e` can beat the old record.
    /// `da`, `db`: longest trails from the two ends.
    #[inline(always)]
    fn len_with(&self, p: usize, e: usize, enemy: u64, da: u8, db: u8) -> u8 {
        let base = self.s.road_len[p];
        if da > 0 && db > 0 {
            // both ends already have roads: if they are connected the two halves may share edges
            let own = self.s.roads[p];
            let [a, b] = self.t.edge_nodes[e];
            if self.joined(own, enemy, a as usize, b as usize) { return self.longest_of(own | 1 << e, enemy).max(base); }
        }
        base.max(1 + da + db)
    }

    fn road_title<const N: usize>(&mut self) {
        let s = &mut self.s;
        let np = N;
        let old = s.road_own;
        let mx = *s.road_len[..np].iter().max().unwrap();
        if old != NONE && s.road_len[old as usize] == mx && mx >= 5 { return; }
        if mx < 5 { s.road_own = NONE; }
        else {
            let c = s.road_len[..np].iter().filter(|x| **x == mx).count();
            s.road_own = if c == 1 { s.road_len[..np].iter().position(|x| *x == mx).unwrap() as u8 } else { NONE };
        }
        if old != s.road_own {
            if old != NONE { self.d[old as usize].pts -= 2; }
            if self.s.road_own != NONE { self.d[self.s.road_own as usize].pts += 2; }
        }
    }

    #[inline(always)]
    fn pay<const N: usize>(&mut self, p: usize, c: Cards) { self.s.hand[p].0 -= c.0; self.s.bank.0 += c.0; self.bel.spend::<N>(p, c); }

    pub fn put_road<const N: usize>(&mut self, p: usize, e: usize) {
        let own = self.s.roads[p];
        let enemy = self.s.occ & !(self.s.sett[p] | self.s.city[p]);
        let [a, b] = self.t.edge_nodes[e];
        let (a, b) = (a as usize, b as usize);
        let loop_ = self.d[p].looped;
        let (da, db) = (self.depth(loop_, own, enemy, a), self.depth(loop_, own, enemy, b));
        let l = self.len_with(p, e, enemy, da, db);
        let touched = ends(own);
        if !loop_ && touched >> a & touched >> b & 1 == 1 && self.joined(own, 0, a, b) { self.d[p].looped = true; }
        self.s.roads[p] |= 1 << e;
        self.s.all_roads |= 1 << e;
        let longer = l != self.s.road_len[p];
        self.s.road_len[p] = l;
        if longer { self.road_title::<N>(); }
        for q in 0..N { if q == p || (self.d[q].reach_ok && self.uses(q, e)) { self.d[q].reach_ok = false; } }
    }
    pub fn put_settle<const N: usize>(&mut self, p: usize, n: usize) {
        self.s.sett[p] |= 1 << n;
        self.s.occ |= 1 << n;
        let mut shut = 1u64 << n;
        if self.rules.distance { shut |= self.t.nbr[n]; }
        self.s.blocked |= shut;
        let mut cut = false;
        for q in 0..N {
            let d = &mut self.d[q];
            if d.visited & shut != 0 { d.site_key = NONE; }
            if q == p { if d.level[0] >> n & 1 == 0 { d.reach_ok = false; } continue; }
            if d.visited >> n & 1 == 1 { d.reach_ok = false; }
            if (self.s.roads[q] & self.t.edge_nbr[n]).count_ones() >= 2 { self.s.road_len[q] = self.longest(q); cut = true; }
        }
        if cut { self.road_title::<N>(); }
        self.d[p].pts += 1;
        self.collect(p, n, 1);
        self.refresh(p);
    }
    fn put_city(&mut self, p: usize, n: usize) {
        self.s.sett[p] &= !(1 << n);
        self.s.city[p] |= 1 << n;
        self.d[p].pts += 1;
        self.collect(p, n, 1);
        self.refresh(p);
    }
    /// Turns a freshly placed settlement into a city (board setup).
    pub fn upgrade(&mut self, p: usize, n: usize) { self.put_city(p, n); }

    // same operations for callers that do not know the player count at compile time
    pub fn put_road_d(&mut self, p: usize, e: usize) { match self.s.np { 2 => self.put_road::<2>(p, e), 3 => self.put_road::<3>(p, e), _ => self.put_road::<4>(p, e) } }
    pub fn put_settle_d(&mut self, p: usize, n: usize) { match self.s.np { 2 => self.put_settle::<2>(p, n), 3 => self.put_settle::<3>(p, n), _ => self.put_settle::<4>(p, n) } }

    // ---------- map search ----------
    /// Corners first reached at each road distance (0-4).
    #[inline(always)]
    fn build_reach(&mut self, p: usize) {
        if self.d[p].reach_ok { return; }
        let s = &self.s;
        let mine = s.sett[p] | s.city[p];
        let pass = !(s.occ & !mine);
        let free = self.t.all_edges & !s.all_roads;
        let d = &mut self.d[p];
        d.reach_ok = true;
        d.site_key = NONE;
        let mut level = mine | ends(s.roads[p]);
        let mut seen = level;
        for dist in 0..4 {
            d.level[dist] = level;
            level = step(level & pass, free) & !seen;
            seen |= level;
        }
        d.level[4] = level;
        d.visited = seen;
    }

    /// First road on the way to corner `n`, walking back through the levels.
    fn first_road(&self, p: usize, mut n: usize) -> u8 {
        let s = &self.s;
        let d = &self.d[p];
        let pass = !(s.occ & !(s.sett[p] | s.city[p]));
        let free = self.t.all_edges & !s.all_roads;
        let mut k = d.level.iter().position(|l| l >> n & 1 == 1).unwrap();
        let mut e = NONE as usize;
        while k > 0 {
            k -= 1;
            let m = (step(1 << n, free) & d.level[k] & pass).trailing_zeros() as usize;
            e = m.min(n) + if m.abs_diff(n) == 1 { 0 } else { 64 };
            n = m;
        }
        e as u8
    }

    /// Could taking side `e` away change p's levels? Only if it leads from one level to the next.
    #[inline(always)]
    fn uses(&self, p: usize, e: usize) -> bool {
        let m = self.t.edge_mask[e];
        let l = &self.d[p].level;
        (0..4).any(|k| m & l[k] != 0 && m & l[k + 1] != 0)
    }

    /// Best open corner at each road distance, for the current leading score.
    fn sites(&mut self, p: usize, lead: u8, hp: f32) {
        self.build_reach(p);
        if self.d[p].site_key == lead { return; }
        self.values(p);
        let st = self.style[p].port;
        let d = &mut self.d[p];
        d.site_key = lead;
        let mut port = [0f32; 7];
        for k in 0..5 { if d.ratio.get(k) > 2 { port[k + 1] = st * (0.3 + d.rate.0[k]); } }
        if d.ratio.get(0) == 4 { port[6] = st * 0.6; }
        for i in 0..4 {
            let (mut bv, mut bn) = (-1f32, NONE);
            let mut x = d.level[i] & !self.s.blocked;
            while x != 0 {
                let n = x.trailing_zeros() as usize; x &= x - 1;
                let v = hp * d.val[n] + port[self.b.port[n] as usize];
                if v > bv { bv = v; bn = n as u8; }
            }
            d.site_v[i] = bv; d.site_n[i] = bn;
        }
    }

    fn best_city(&mut self, p: usize) {
        if self.d[p].city_ok { return; }
        self.values(p);
        let d = &mut self.d[p];
        d.city_ok = true;
        let (mut bv, mut bn) = (-1f32, 0);
        let mut x = self.s.sett[p];
        while x != 0 { let n = x.trailing_zeros() as usize; x &= x - 1; if d.val[n] > bv { bv = d.val[n]; bn = n; } }
        d.city_v = bv; d.city_n = bn as u8;
    }

    /// Edge that most extends p's longest road, or NONE when nothing helps.
    #[inline(never)]
    fn best_extension(&self, p: usize) -> u8 {
        let mine = self.s.sett[p] | self.s.city[p];
        let enemy = self.s.occ & !mine;
        let net = (mine | ends(self.s.roads[p])) & !enemy;
        // free sides with at least one end in the network
        let near = (net | net >> 1) as u128 | ((net | net >> 11) as u128) << 64;
        let mut cand = near & self.t.all_edges & !self.s.all_roads;
        let base = self.s.road_len[p];
        let own = self.s.roads[p];
        let (mut known, mut dep) = (0u64, [0u8; NN]);
        let (mut best, mut bs) = (NONE, 0i32);
        while cand != 0 {
            let i = cand.trailing_zeros() as usize; cand &= cand - 1;
            let [a, b] = self.t.edge_nodes[i];
            for n in [a as usize, b as usize] { if known >> n & 1 == 0 { known |= 1 << n; dep[n] = self.depth(self.d[p].looped, own, enemy, n); } }
            let l = self.len_with(p, i, enemy, dep[a as usize], dep[b as usize]);
            if l > base {
                let mut free = 0;
                let mut y = self.t.edge_mask[i] & !net & !enemy;
                while y != 0 { let n = y.trailing_zeros() as usize; y &= y - 1; free += (self.t.edge_nbr[n] & !self.s.all_roads).count_ones() as i32; }
                let v = l as i32 * 8 + free;
                if v > bs { bs = v; best = i as u8; }
            }
        }
        best
    }

    // ---------- policy ----------
    fn army_need(&self, p: usize) -> u8 {
        let s = &self.s;
        if s.army_own == p as u8 { return 0; }
        let t = if s.army_own == NONE { 3 } else { s.knights[s.army_own as usize] + 1 };
        t.saturating_sub(s.knights[p] + s.dev[p].get(KNIGHT))
    }
    #[inline(always)]
    fn road_need(&self, p: usize) -> u8 {
        let s = &self.s;
        if s.road_own == p as u8 { return 0; }
        let t = if s.road_own == NONE { 5 } else { s.road_len[s.road_own as usize] + 1 };
        t.saturating_sub(s.road_len[p])
    }

    /// Turns a goal into a target, or None if it can no longer be done.
    fn price(&mut self, p: usize, g: Goal) -> Option<Target> {
        let mut dist = 0;
        let cost = match g {
            Goal::City(n) => { if self.s.sett[p] >> n & 1 == 0 || self.s.city[p].count_ones() >= 4 { return None; } C_CITY }
            Goal::Settle(n) => {
                if self.s.sett[p].count_ones() >= 5 || self.s.blocked >> n & 1 == 1 { return None; }
                self.build_reach(p);
                let d = &self.d[p];
                dist = d.level.iter().position(|l| l >> n & 1 == 1)? as u8;
                if self.s.roads[p].count_ones() + dist as u32 > 15 { return None; }
                Cards(C_SETTLE.0 + C_ROAD.0 * dist as u64)
            }
            Goal::Road => {
                dist = self.road_need(p);
                if dist == 0 || self.s.roads[p].count_ones() + dist as u32 > 15 { return None; }
                Cards(C_ROAD.0 * dist as u64)
            }
            Goal::Army => { if self.army_need(p) == 0 || self.s.deck_n == 0 { return None; } C_DEV }
            Goal::Dev => { if self.s.deck_n == 0 { return None; } C_DEV }
        };
        Some(Target { goal: g, dist, cost })
    }

    fn choose<const N: usize>(&mut self, p: usize, skip: u8) -> Option<Target> {
        if p == self.hero {
            while self.plan_i < self.plan.len() {
                let g = self.plan[self.plan_i];
                if let Some(t) = self.price(p, g) { return Some(t); }
                self.plan_i += 1; // finished or no longer possible
            }
        }
        let st = self.style[p];
        let np = N;
        let goal = self.rules.vp_to_win;
        let mut lead = 0;
        for q in 0..np { lead = lead.max(self.d[q].pts); }
        let horizon = ((goal as f32 - lead as f32) / 7.0).clamp(0.1, 1.0);
        let hp = st.prod * horizon;
        let nsett = self.s.sett[p].count_ones();
        let ncity = self.s.city[p].count_ones();
        let nroad = self.s.roads[p].count_ones() as u8;
        let vp = self.vp(p);
        let w1 = if vp + 1 >= goal { st.win } else { 1.0 };
        let w2 = if vp + 2 >= goal { st.win } else { 1.0 };
        let mut num = F8::ZERO;
        let mut live = 0u8;
        if ncity < 4 && nsett > 0 {
            self.best_city(p);
            num.0[0] = st.city * (1.0 + hp * self.d[p].city_v) * w1;
            live |= 1;
        }
        if nsett < 5 {
            self.sites(p, lead, hp);
            let d = &self.d[p];
            const RISK: [f32; 4] = [1.0, 1.0 - 0.12, 1.0 - 0.12 * 2.0, 1.0 - 0.12 * 3.0];
            for i in 0..4 {
                if d.site_n[i] == NONE || nroad + i as u8 > 15 { continue; }
                num.0[1 + i] = st.settle * (1.0 + d.site_v[i]) * w1 * RISK[i];
                live |= 2 << i;
            }
        }
        if self.s.deck_n > 0 && skip & 1 == 0 {
            let mut v = st.dev + 0.2 * w1;
            let k = self.army_need(p);
            if k > 0 && k <= 3 { v += st.army * 2.0 * w2 * 0.56 / k as f32; }
            num.0[L_DEV] = v;
            live |= 1 << L_DEV;
        }
        let k = self.road_need(p);
        let mut table = &NEED[0];
        if k > 0 && k <= 4 && skip & 2 == 0 && nroad + k <= 15 {
            table = &NEED[k as usize];
            num.0[L_ROAD] = st.road * 2.0 * w2 * if self.s.road_own != NONE { 1.25 } else { 1.0 };
            live |= 1 << L_ROAD;
        }
        if live == 0 { return None; }
        let d = &self.d[p];
        let e = eta8(self.s.hand[p], table, &d.rate, &d.inv, live);
        for i in 0..8 { num.0[i] *= self.whim.0[i]; }
        Some(match best8(&num, &e, st.t0, live) {
            0 => Target { goal: Goal::City(d.city_n), dist: 0, cost: C_CITY },
            L_DEV => Target { goal: Goal::Dev, dist: 0, cost: C_DEV },
            L_ROAD => Target { goal: Goal::Road, dist: k, cost: Cards(C_ROAD.0 * k as u64) },
            l => Target { goal: Goal::Settle(d.site_n[l - 1]), dist: l as u8 - 1, cost: Cards(C_SETTLE.0 + C_ROAD.0 * (l as u64 - 1)) },
        })
    }

    fn move_robber<const N: usize>(&mut self, p: usize) {
        let (h, v) = self.pick_robber::<N>(p);
        self.rob::<N>(p, h, v);
    }
    /// Where to put the robber and whom to rob, from public scores, card counts, memory and mood.
    fn pick_robber<const N: usize>(&mut self, p: usize) -> (usize, u8) {
        let np = N;
        let mind = self.mind[p];
        let lack = self.s.want[p].minus(self.s.hand[p]).floats();
        let mut thr = [0f32; 4];
        let mut vic = [0f32; 4];
        for q in 0..np {
            if q == p { continue; }
            // unplayed development cards may hide points
            let v = self.d[q].pts as f32 + 0.3 * self.s.dev[q].total() as f32;
            let sore = mind.grudge * self.grudge[p][q];
            thr[q] = v * v.sqrt() * (1.0 + 0.3 * sore);
            let c = self.s.hand[q].total();
            if c > 0 {
                let b = &self.bel.0[p][q];
                let mut hit = 0.0;
                for i in 0..5 { hit += b.0[i] * lack.0[i].min(1.0); }
                vic[q] = 3.0 + 1.5 * v + c.min(4) as f32 + 4.0 * hit / c as f32 + 2.0 * sore;
            }
        }
        let shaky = 2.0 + 25.0 * mind.slip;
        // all hexes at once: blocked pips weighted by threat, plus the best victim on each hex
        let mut v = [0f32; 24];
        let mut vv = [0f32; 24];
        for q in 0..np {
            let c = &self.d[q].on.0;
            if q == p { for h in 0..24 { v[h] -= 60.0 * c[h] * self.b.pip_f[h].max(0.5); } }
            else { for h in 0..24 { v[h] += c[h] * self.b.pip_f[h] * thr[q]; vv[h] = vv[h].max(c[h].min(1.0) * vic[q]); } }
        }
        let (mut best, mut bh) = (f32::MIN, 0);
        for h in 0..NH {
            if h as u8 == self.s.robber { continue; }
            let x = v[h] + vv[h] + self.rng.f() * shaky;
            if x > best { best = x; bh = h; }
        }
        let mut bt = 0u8;
        for q in 0..np { if q != p && self.d[q].on.0[bh] > 0.0 { bt |= 1 << q; } }
        let (mut vv, mut vq) = (0.0, NONE);
        for q in 0..np { if bt >> q & 1 == 1 && vic[q] > vv { vv = vic[q]; vq = q as u8; } }
        (bh, vq)
    }
    pub fn rob<const N: usize>(&mut self, p: usize, h: usize, victim: u8) {
        let m = self.t.hex_mask[h] | self.t.hex_mask[self.s.robber as usize];
        self.s.robber = h as u8;
        for q in 0..N { if (self.s.sett[q] | self.s.city[q]) & m != 0 { self.refresh(q); } }
        if victim != NONE {
            let v = victim as usize;
            let c = self.s.hand[v].total();
            if c > 0 {
                let mut k = self.rng.below(c) as u8;
                for i in 0..5 { let n = self.s.hand[v].get(i); if k < n { self.s.hand[v].sub(i, 1); self.s.hand[p].add(i, 1); self.bel.steal::<N>(p, v, i); break; } k -= n; }
                self.grudge[v][p] += 1.0;
            }
        }
    }

    #[cold]
    fn discard<const N: usize>(&mut self, p: usize) {
        let before = self.s.hand[p];
        let mut k = self.s.hand[p].total() / 2;
        while k > 0 {
            let (mut b, mut bi) = (i32::MIN, 0);
            for i in 0..5 { let n = self.s.hand[p].get(i); if n > 0 { let v = (n as i32 - self.s.want[p].get(i) as i32) * 4 + self.rng.below(3) as i32; if v > b { b = v; bi = i; } } }
            self.s.hand[p].sub(bi, 1); self.s.bank.add(bi, 1); k -= 1;
        }
        self.bel.spend::<N>(p, Cards(before.0 - self.s.hand[p].0));
    }

    pub fn produce<const N: usize>(&mut self, r: usize) {
        let np = N;
        let mut g = self.gain[r];
        let h = self.s.robber as usize;
        if self.b.num[h] as usize == r && self.b.res[h] < 5 { for p in 0..np { g.0[p] -= (self.on_hex(p, h) as u64) << (8 * self.b.res[h]); } }
        let sum = Cards(g.0[0] + g.0[1] + g.0[2] + g.0[3]);
        if sum.0 == 0 { return; }
        if !self.s.bank.has(sum) {
            // the bank runs short: nobody collects that resource unless only one player is due
            for k in 0..5 {
                let left = self.s.bank.get(k);
                if sum.get(k) <= left { continue; }
                let who = (0..np).filter(|p| Cards(g.0[*p]).get(k) > 0).count();
                for p in 0..np { let c = Cards(g.0[p]).get(k); let keep = if who > 1 { 0 } else { c.min(left) }; g.0[p] -= ((c - keep) as u64) << (8 * k); }
            }
        }
        for p in 0..4 { self.s.hand[p].0 += g.0[p]; }
        self.s.bank.0 -= g.0[0] + g.0[1] + g.0[2] + g.0[3];
        for p in 0..np { if g.0[p] != 0 { self.bel.gain::<N>(p, Cards(g.0[p])); } }
        if self.track { for p in 0..np { for k in 0..5 { self.gained[p][k] += Cards(g.0[p]).get(k) as u16; } } }
    }

    #[inline(never)]
    fn play_knight<const N: usize>(&mut self, p: usize) {
        self.count_knight(p);
        self.move_robber::<N>(p);
    }
    /// Reveals a knight and settles who has the largest army.
    pub fn count_knight(&mut self, p: usize) {
        self.s.dev[p].sub(KNIGHT, 1);
        self.s.knights[p] += 1;
        self.s.dev_used = true;
        let k = self.s.knights[p];
        let old = self.s.army_own;
        if k >= 3 && old != p as u8 && (old == NONE || k > self.s.knights[old as usize]) {
            if old != NONE { self.d[old as usize].pts -= 2; }
            self.d[p].pts += 2;
            self.s.army_own = p as u8;
        }
    }

    /// The offer `p` would announce to the table: (card wanted, card given, how many given).
    /// `again` = the first offer was turned down. Uses p's own cards, public incomes and p's memory.
    fn pick_offer<const N: usize>(&self, p: usize, cost: Cards, again: bool) -> Option<(usize, usize, u8)> {
        if self.vis(p) + 2 > self.rules.vp_to_win { return None; } // nobody deals with someone about to win
        let hand = self.s.hand[p];
        let (spare, miss) = (hand.minus(cost), cost.minus(hand));
        if spare.0 == 0 || miss.0 == 0 { return None; }
        let mut held = [0f32; 8];
        let mut wish = [0f32; 8];
        for q in 0..N {
            if q == p || self.vis(q) + 2 > self.rules.vp_to_win { continue; }
            let (b, r) = (&self.bel.0[p][q], &self.d[q].rate);
            for i in 0..8 { held[i] += b.0[i]; wish[i] += (1.0 - 1.5 * r.0[i]).max(0.0) - 0.3 * b.0[i]; }
        }
        // ask for what we make least of, if we think anyone has it
        let (mut m, mut mv) = (9, f32::MAX);
        for i in 0..5 { let v = self.d[p].rate.0[i]; if miss.get(i) > 0 && held[i] >= 0.35 && v < mv { mv = v; m = i; } }
        if m == 9 { return None; }
        // give what we have too much of, preferably something others seem short of
        let (mut g, mut gv) = (9, f32::MIN);
        for i in 0..5 { let n = spare.get(i); let v = n as f32 + 1.5 * wish[i]; if n > 0 && (!again || n > 1) && v > gv { gv = v; g = i; } }
        if g == 9 { return None; }
        Some((m, g, 1 + again as u8))
    }

    /// Would `q` take it? Only q's own cards and plans, public scores and q's feelings about `p`.
    fn says_yes(&self, q: usize, p: usize, m: usize, g: usize, n: u8) -> f32 {
        let have = self.s.hand[q].get(m);
        if have == 0 || self.vis(q) + 2 > self.rules.vp_to_win { return 0.0; }
        let extra = have > self.s.want[q].get(m);
        let useful = self.s.want[q].get(g) > self.s.hand[q].get(g);
        let base = match (extra, useful) { (true, true) => 1.0, (true, false) => 0.25 + 0.35 * (n - 1) as f32, (false, true) => 0.15 * n as f32, _ => 0.02 };
        let mind = &self.mind[q];
        let (a, b) = (self.vis(p) as f32, self.vis(q) as f32);
        let danger = 0.5 * (a - 6.0).max(0.0) + if a > b + 1.0 { 0.3 } else { 0.0 };
        let sore = (0.25 * mind.grudge * self.grudge[q][p]).min(0.7);
        base * mind.generous * self.rules.accept / (1.0 + mind.wary * danger) * (1.0 - sore)
    }

    /// Announce an offer; everyone answers; the proposer picks the least dangerous taker.
    fn player_trade<const N: usize>(&mut self, p: usize, cost: Cards, again: bool) -> bool {
        let Some((m, g, n)) = self.pick_offer::<N>(p, cost, again) else { return false };
        self.note(Move::Offer(m as u8, g as u8, n));
        self.offer::<N>(p, m, g, n)
    }
    fn offer<const N: usize>(&mut self, p: usize, m: usize, g: usize, n: u8) -> bool {
        let (mut who, mut low) = (NONE, f32::MAX);
        for q in 0..N {
            if q == p { continue; }
            let yes = self.rng.f() < self.says_yes(q, p, m, g, n);
            let v = self.vis(q) as f32 + 0.5 * self.rng.f();
            if yes && v < low { low = v; who = q as u8; }
        }
        if who == NONE { return false; }
        let q = who as usize;
        self.swap::<N>(p, q, Cards((n as u64) << (8 * g)), Cards(1 << (8 * m)));
        self.trades += 1;
        true
    }

    fn swap<const N: usize>(&mut self, p: usize, q: usize, give: Cards, get: Cards) {
        self.s.hand[p].0 = self.s.hand[p].0 - give.0 + get.0;
        self.s.hand[q].0 = self.s.hand[q].0 - get.0 + give.0;
        self.bel.spend::<N>(p, give); self.bel.gain::<N>(p, get);
        self.bel.spend::<N>(q, get); self.bel.gain::<N>(q, give);
    }

    /// Bank and port trades that complete `cost` exactly now. Does nothing if they cannot.
    fn bank_trade<const N: usize>(&mut self, p: usize, cost: Cards, partial: bool) -> bool {
        let ratio = self.d[p].ratio;
        // nothing to sell: by far the most common case
        if !self.s.hand[p].any_ge(Cards(cost.0 + ratio.0)) { return false; }
        // count the sales our surplus allows; too few (or nothing missing) means no deal
        let (miss, spare) = (cost.minus(self.s.hand[p]).total(), self.s.hand[p].minus(cost));
        const DIV: [[u8; 32]; 5] = { let mut d = [[0; 32]; 5]; let mut r = 2; while r < 5 { let mut n = 0; while n < 32 { d[r][n] = (n / r) as u8; n += 1; } r += 1; } d };
        let mut sales = 0;
        for i in 0..5 { sales += DIV[ratio.get(i) as usize % 5][spare.get(i) as usize % 32] as u32; }
        if miss == 0 || (!partial && sales < miss) { return false; }
        let mut h = self.s.hand[p];
        let mut bank = self.s.bank;
        let mut done = false;
        let mut sale = Move::End;
        for m in 0..5 {
            while h.get(m) < cost.get(m) {
                let (mut g, mut gv) = (9, i32::MIN);
                for i in 0..5 {
                    if i == m { continue; }
                    let left = h.get(i) as i32 - cost.get(i) as i32 - ratio.get(i) as i32;
                    if left >= 0 { let v = left - 3 * ratio.get(i) as i32; if v > gv { gv = v; g = i; } }
                }
                if g == 9 || bank.get(m) == 0 { if partial { break; } return false; }
                h.sub(g, ratio.get(g)); bank.add(g, ratio.get(g)); h.add(m, 1); bank.sub(m, 1); if !done { sale = Move::Bank(g as u8, ratio.get(g), m as u8); } done = true;
            }
        }
        if done {
            self.note(sale);
            let old = self.s.hand[p];
            self.bel.spend::<N>(p, old.minus(h));
            self.bel.gain::<N>(p, h.minus(old));
            self.s.hand[p] = h; self.s.bank = bank;
        }
        done
    }

    /// Executes one step toward the target if affordable. Returns true if something was built.
    fn act<const N: usize>(&mut self, p: usize, t: &Target) -> bool {
        let h = self.s.hand[p];
        match t.goal {
            Goal::City(n) => if h.has(C_CITY) { self.note(Move::City(n)); self.pay::<N>(p, C_CITY); self.put_city(p, n as usize); return true; },
            Goal::Settle(n) => {
                if t.dist == 0 { if h.has(C_SETTLE) { self.note(Move::Settle(n)); self.pay::<N>(p, C_SETTLE); self.put_settle::<N>(p, n as usize); return true; } }
                else if h.has(C_ROAD) { self.pay::<N>(p, C_ROAD); let e = self.first_road(p, n as usize); self.note(Move::Road(e)); self.put_road::<N>(p, e as usize); return true; }
            }
            Goal::Road => if h.has(C_ROAD) {
                let e = self.best_extension(p);
                if e != NONE { self.note(Move::Road(e)); self.pay::<N>(p, C_ROAD); self.put_road::<N>(p, e as usize); return true; }
            },
            Goal::Army | Goal::Dev => if h.has(C_DEV) && self.s.deck_n > 0 {
                self.note(Move::Buy);
                self.pay::<N>(p, C_DEV);
                // deal lazily: pick a random remaining card
                let k = self.deck.below(self.s.deck_n as u32) as usize;
                self.s.deck_n -= 1;
                self.s.deck.swap(k, self.s.deck_n as usize);
                let c = self.s.deck[self.s.deck_n as usize] as usize;
                self.s.dev[p].add(c, 1);
                self.s.fresh.add(c, 1);
                return true;
            },
        }
        false
    }

    fn play_dev<const N: usize>(&mut self, p: usize, t: &Target) -> bool {
        // playable road building, plenty or monopoly cards, tested together
        let ready = Cards(self.s.dev[p].0 - self.s.fresh.0);
        if self.s.dev_used || ready.0 >> 16 == 0 { return false; }
        if ready.get(RB) > 0 && self.s.roads[p].count_ones() <= 13 && (t.dist > 0 || self.road_need(p) <= 2) {
            self.s.dev[p].sub(RB, 1); self.s.dev_used = true;
            let mut built = [NONE; 2];
            for i in 0..2 {
                let mut e = NONE;
                if let Goal::Settle(n) = t.goal {
                    self.build_reach(p);
                    let d = &self.d[p];
                    if self.s.blocked >> n & 1 == 0 && d.visited >> n & 1 == 1 && d.level[0] >> n & 1 == 0 { e = self.first_road(p, n as usize); }
                }
                if e == NONE { e = self.best_extension(p); }
                if e != NONE { self.put_road::<N>(p, e as usize); built[i] = e; }
            }
            if built[0] != NONE { self.note(Move::Roads(built[0], built[1])); }
            return true;
        }
        let short = t.cost.minus(self.s.hand[p]);
        let miss = short.total();
        if miss == 0 { return false; }
        if ready.get(YOP) > 0 && miss <= 2 {
            self.s.dev[p].sub(YOP, 1); self.s.dev_used = true;
            let old = self.s.hand[p];
            let mut k = 2;
            for i in 0..5 { while k > 0 && self.s.hand[p].get(i) < t.cost.get(i) && self.s.bank.get(i) > 0 { self.s.hand[p].add(i, 1); self.s.bank.sub(i, 1); k -= 1; } }
            for i in [4, 3, 0, 1, 2] { if k > 0 && self.s.bank.get(i) > 0 { self.s.hand[p].add(i, 1); self.s.bank.sub(i, 1); k -= 1; } }
            let new = self.s.hand[p].minus(old);
            if new.total() == 2 { let a = (0..5).find(|i| new.get(*i) > 0).unwrap(); let b = (0..5).rev().find(|i| new.get(*i) > 0).unwrap(); self.note(Move::Plenty(a as u8, b as u8)); }
            self.bel.gain::<N>(p, new);
            return true;
        }
        if ready.get(MONO) > 0 {
            if let Some(k) = self.pick_monopoly::<N>(p, short) {
                self.note(Move::Monopoly(k as u8));
                self.take_all::<N>(p, k);
                return true;
            }
        }
        false
    }
    fn take_all<const N: usize>(&mut self, p: usize, k: usize) {
        self.s.dev[p].sub(MONO, 1); self.s.dev_used = true;
        let mut all = 0;
        for q in 0..N { if q != p {
            let c = self.s.hand[q].get(k);
            self.s.hand[q].sub(k, c); self.s.hand[p].add(k, c); all += c;
            let left = self.s.hand[q].total();
            self.bel.emptied::<N>(q, k, left);
            if c > 0 { self.grudge[q][p] += 1.0; }
        } }
        self.bel.gain::<N>(p, Cards((all as u64) << (8 * k)));
    }

    /// Which card to name for Monopoly: the missing one we believe is out there most, if it seems worth it.
    fn pick_monopoly<const N: usize>(&self, p: usize, short: Cards) -> Option<usize> {
        let (mut k, mut best) = (9, 1.5);
        for i in 0..5 { if short.get(i) > 0 { let mut c = 0.0; for q in 0..N { if q != p { c += self.bel.0[p][q].0[i]; } } if c > best { best = c; k = i; } } }
        if k < 9 { Some(k) } else { None }
    }

    /// Everything `p` would decide right now, for the blindness test.
    fn decisions<const N: usize>(&self, p: usize) -> [i32; 12] {
        let mut m = *self;
        let mut o = [-1; 12];
        m.new_turn::<N>(p);
        if let Some(t) = m.choose::<N>(p, 0) {
            m.s.want[p] = t.cost;
            (o[0], o[1]) = match t.goal { Goal::Settle(n) => (0, n as i32), Goal::City(n) => (1, n as i32), Goal::Road => (2, 0), Goal::Army => (3, 0), Goal::Dev => (4, 0) };
            for (k, again) in [(2, false), (5, true)] { if let Some((a, b, c)) = m.pick_offer::<N>(p, t.cost, again) { o[k] = a as i32; o[k + 1] = b as i32; o[k + 2] = c as i32; } }
            if let Some(k) = m.pick_monopoly::<N>(p, t.cost.minus(m.s.hand[p])) { o[8] = k as i32; }
        }
        let (h, v) = m.pick_robber::<N>(p);
        o[9] = h as i32; o[10] = v as i32;
        o
    }
    /// Shuffles everything `p` cannot see (others' cards, plans and characters, the deck) and checks that p decides the same.
    pub fn blind(&self, p: usize, r: &mut Rng) {
        fn go<const N: usize>(a: &Sim, p: usize, r: &mut Rng) {
            let mut b = *a;
            let others: Vec<usize> = (0..N).filter(|q| *q != p).collect();
            let mut cards: Vec<usize> = vec![];
            let mut devs: Vec<u8> = b.s.deck[..b.s.deck_n as usize].to_vec();
            // the bank goes into the shuffle too: otherwise the opponents' combined total of a card would never change
            for i in 0..5 { for _ in 0..b.s.bank.get(i) { cards.push(i); } }
            for &q in &others { for i in 0..5 { for _ in 0..b.s.hand[q].get(i) { cards.push(i); } for _ in 0..b.s.dev[q].get(i) { devs.push(i as u8); } } }
            for &q in &others {
                let (n, d) = (b.s.hand[q].total(), b.s.dev[q].total());
                b.s.hand[q] = Cards(0); b.s.dev[q] = Cards(0);
                for _ in 0..n { let k = r.below(cards.len() as u32) as usize; b.s.hand[q].add(cards.swap_remove(k), 1); }
                for _ in 0..d { let k = r.below(devs.len() as u32) as usize; b.s.dev[q].add(devs.swap_remove(k) as usize, 1); }
                b.s.want[q] = Cards::new([r.below(3) as u8, 1, 0, r.below(3) as u8, 2]);
                b.mind[q] = people()[r.below(POOL as u32) as usize].mind;
                for o in 0..N { b.bel.0[q][o] = F8::ZERO; b.grudge[q][o] = 9.0 * r.f(); }
            }
            b.s.bank = Cards(0);
            for i in cards { b.s.bank.add(i, 1); }
            b.s.deck[..devs.len()].copy_from_slice(&devs);
            assert_eq!(a.decisions::<N>(p), b.decisions::<N>(p), "player {p} acted on something they cannot see");
        }
        match self.s.np { 2 => go::<2>(self, p, r), 3 => go::<3>(self, p, r), _ => go::<4>(self, p, r) }
    }

    /// Memory fades, tempers cool, and today's misjudgements are drawn.
    #[inline(always)]
    fn new_turn<const N: usize>(&mut self, p: usize) {
        let m = self.mind[p];
        for q in 0..N { if q != p { let c = self.s.hand[q].total(); self.bel.fade(p, q, m.forget, &self.d[q].rate, c); self.grudge[p][q] *= 0.8; } }
        self.whim = F8([1.0; 8]);
        if m.slip > 0.0 { for i in 0..7 { self.whim.0[i] = 1.0 + m.slip * (2.0 * self.rng.f() - 1.0); } }
    }

    /// Carries out one chosen move. The caller makes sure it is legal.
    pub fn make(&mut self, p: usize, mv: Move) { match self.s.np { 2 => self.make_n::<2>(p, mv), 3 => self.make_n::<3>(p, mv), _ => self.make_n::<4>(p, mv) } }
    fn make_n<const N: usize>(&mut self, p: usize, mv: Move) {
        match mv {
            Move::Roll => self.hold = true,
            Move::End => {}
            Move::Settle(n) => { self.pay::<N>(p, C_SETTLE); self.put_settle::<N>(p, n as usize); }
            Move::City(n) => { self.pay::<N>(p, C_CITY); self.put_city(p, n as usize); }
            Move::Road(e) => { self.pay::<N>(p, C_ROAD); self.put_road::<N>(p, e as usize); }
            Move::Buy => { self.act::<N>(p, &Target { goal: Goal::Dev, dist: 0, cost: C_DEV }); }
            Move::Bank(g, n, m) => {
                let (give, get) = (Cards((n as u64) << (8 * g)), Cards(1 << (8 * m)));
                self.s.hand[p].0 = self.s.hand[p].0 - give.0 + get.0;
                self.s.bank.0 = self.s.bank.0 + give.0 - get.0;
                self.bel.spend::<N>(p, give); self.bel.gain::<N>(p, get);
            }
            Move::Offer(m, g, n) => { self.offers += 1; self.offer::<N>(p, m as usize, g as usize, n); }
            Move::Deal(q, give, get) => self.swap::<N>(p, q as usize, give, get),
            Move::Knight(h, v) => { self.count_knight(p); self.rob::<N>(p, h as usize, v); }
            Move::Robber(h, v) => self.rob::<N>(p, h as usize, v),
            Move::Roads(a, b) => { self.s.dev[p].sub(RB, 1); self.s.dev_used = true; self.put_road::<N>(p, a as usize); if b != NONE { self.put_road::<N>(p, b as usize); } }
            Move::Plenty(a, b) => {
                self.s.dev[p].sub(YOP, 1); self.s.dev_used = true;
                for k in [a, b] { if self.s.bank.get(k as usize) > 0 { self.s.hand[p].add(k as usize, 1); self.s.bank.sub(k as usize, 1); self.bel.gain::<N>(p, Cards(1 << (8 * k))); } }
            }
            Move::Monopoly(k) => self.take_all::<N>(p, k as usize),
            Move::Discard(c) => self.pay::<N>(p, c),
        }
    }
    /// What the bots do after a 7: discard, or move the robber.
    pub fn bot_discard(&mut self, p: usize) { match self.s.np { 2 => self.discard::<2>(p), 3 => self.discard::<3>(p), _ => self.discard::<4>(p) } }
    pub fn bot_robber(&mut self, p: usize) { match self.s.np { 2 => self.move_robber::<2>(p), 3 => self.move_robber::<3>(p), _ => self.move_robber::<4>(p) } }
    /// Lets everyone settle on what they are saving for, when joining a game in progress.
    pub fn make_plans(&mut self) {
        for p in 0..self.s.np as usize {
            let t = match self.s.np { 2 => self.choose::<2>(p, 0), 3 => self.choose::<3>(p, 0), _ => self.choose::<4>(p, 0) };
            if let Some(t) = t { self.s.want[p] = t.cost; }
        }
    }
    /// The first thing this player's own judgement would do for the rest of the turn (after the roll).
    pub fn policy_move(&self, p: usize) -> Move {
        let mut m = *self;
        m.tracing = true;
        m.resume = true;
        m.turn(p, true);
        m.trace.unwrap_or(Move::End)
    }
    /// The same, once the table has had enough of this turn's offers.
    pub fn policy_without_offers(&self, p: usize) -> Move { let mut m = *self; m.rules.accept = 0.0; m.offers = 99; m.policy_move(p) }
    pub fn produce_d(&mut self, r: usize) { match self.s.np { 2 => self.produce::<2>(r), 3 => self.produce::<3>(r), _ => self.produce::<4>(r) } }
    /// One opening placement (settlement and road), chosen by the bot unless given.
    pub fn draft_one(&mut self, first: usize, k: usize, corner: u8, road: u8) {
        let np = self.s.np as usize;
        let p = (first + if k < np { k } else { 2 * np - 1 - k }) % np;
        let hero = std::mem::replace(&mut self.hero, p);
        let f = [corner];
        self.draft_range(first, k, k + 1, if corner == NONE { &[] } else { &f }, road);
        self.hero = hero;
    }
    pub fn policy_robber(&self, p: usize) -> (u8, u8) { let mut m = *self; let (h, v) = match m.s.np { 2 => m.pick_robber::<2>(p), 3 => m.pick_robber::<3>(p), _ => m.pick_robber::<4>(p) }; (h as u8, v) }
    pub fn income(&self, p: usize, r: usize) -> Cards {
        let mut g = Cards(self.gain[r].0[p]);
        let h = self.s.robber as usize;
        if self.b.num[h] as usize == r && self.b.res[h] < 5 { g.sub(self.b.res[h] as usize, self.on_hex(p, h) as u8); }
        g
    }
    pub fn touches(&self, p: usize, h: usize) -> bool { self.on_hex(p, h) > 0 }
    /// Open corners where `p` could settle this moment, and sides where `p` could build a road.
    pub fn open_corners(&mut self, p: usize) -> u64 { self.build_reach(p); self.d[p].level[0] & !self.s.blocked }
    pub fn open_sides(&self, p: usize) -> u128 {
        let mine = self.s.sett[p] | self.s.city[p];
        let net = (mine | ends(self.s.roads[p])) & !(self.s.occ & !mine);
        ((net | net >> 1) as u128 | ((net | net >> 11) as u128) << 64) & self.t.all_edges & !self.s.all_roads
    }

    /// One full turn. `rolled` = the dice were already thrown this turn.
    pub fn turn(&mut self, p: usize, rolled: bool) -> bool {
        // compiled once per player count, so every loop over players has a fixed length
        match self.s.np { 2 => self.turn_n::<2>(p, rolled), 3 => self.turn_n::<3>(p, rolled), _ => self.turn_n::<4>(p, rolled) }
    }
    fn turn_n<const N: usize>(&mut self, p: usize, rolled: bool) -> bool {
        let np = N;
        if !std::mem::take(&mut self.resume) { self.s.fresh = Cards(0); self.s.dev_used = false; self.offers = 0; }
        self.new_turn::<N>(p);
        if !rolled {
            let hold = std::mem::take(&mut self.hold);
            if self.s.dev[p].get(KNIGHT) > self.s.fresh.get(KNIGHT) && !self.s.dev_used && !hold { self.play_knight::<N>(p); if self.won(p) { return true; } }
            let r = self.dice.dice();
            if r == 7 {
                for q in 0..np { if self.s.hand[q].total() > 7 { self.discard::<N>(q); } }
                self.move_robber::<N>(p);
            } else { self.produce::<N>(r); }
        }
        let mut skip = 0u8;
        for _ in 0..24 {
            let before = self.plan_i;
            let Some(mut t) = self.choose::<N>(p, skip) else { break };
            if p == self.hero { for k in before..self.plan_i { self.plan_done[k.min(11)] = self.round; } }
            self.s.want[p] = t.cost;
            if self.play_dev::<N>(p, &t) { if self.won(p) { return true; } continue; }
            if self.act::<N>(p, &t) { if self.won(p) { return true; } continue; }
            let hand = self.s.hand[p];
            // road goal that cannot be extended any more
            if t.goal == Goal::Road && hand.has(C_ROAD) { if p == self.hero && self.plan_i < self.plan.len() { self.plan_i += 1; } skip |= 2; continue; }
            if (t.goal == Goal::Road || t.dist > 0) && !hand.has(C_ROAD) { t.cost = C_ROAD; }
            if self.bank_trade::<N>(p, t.cost, false) { continue; }
            let mut dealt = false;
            let mut again = false;
            while self.offers < self.mind[p].patience && !dealt { self.offers += 1; dealt = self.player_trade::<N>(p, t.cost, again); again = true; }
            if dealt { continue; }
            // spend true surplus without delaying the main target
            let spare = self.s.hand[p].minus(t.cost);
            if spare.has(C_CITY) && self.s.sett[p] != 0 && self.s.city[p].count_ones() < 4 {
                self.best_city(p);
                self.note(Move::City(self.d[p].city_n));
                self.pay::<N>(p, C_CITY); self.put_city(p, self.d[p].city_n as usize); if self.won(p) { return true; } continue;
            }
            const BUY: Target = Target { goal: Goal::Dev, dist: 0, cost: C_DEV };
            if spare.has(C_DEV) && self.act::<N>(p, &BUY) { if self.won(p) { return true; } continue; }
            if self.s.hand[p].total() > 7 {
                if self.bank_trade::<N>(p, t.cost, true) { continue; }
                if self.act::<N>(p, &BUY) { if self.won(p) { return true; } continue; }
            }
            break;
        }
        self.won(p)
    }

    /// Snake-draft opening for an empty board. `force` fixes the hero's first settlement.
    pub fn draft(&mut self, first: usize, force: &[u8]) { self.draft_from(first, 0, force, NONE) }
    /// The rest of the draft after `done` placements. `road` fixes the hero's next starting road.
    pub fn draft_from(&mut self, first: usize, done: usize, force: &[u8], road: u8) { self.draft_range(first, done, 2 * self.s.np as usize, force, road) }
    fn draft_range(&mut self, first: usize, done: usize, end: usize, force: &[u8], mut road: u8) {
        let np = self.s.np as usize;
        let mut hk = 0;
        for i in done..end {
            let k = if i < np { i } else { 2 * np - 1 - i };
            let p = (first + k) % np;
            let port_w = 0.04 * self.style[p].port;
            let mut n = NONE;
            if p == self.hero && hk < force.len() && self.s.blocked >> force[hk] & 1 == 0 { n = force[hk]; }
            if p == self.hero { hk += 1; }
            if n == NONE {
                self.values(p);
                let mut b = f32::MIN;
                for m in 0..NN {
                    if self.s.blocked >> m & 1 == 1 { continue; }
                    let port = if self.b.port[m] != 0 { port_w } else { 0.0 };
                    let v = self.d[p].val[m] + port + self.rng.f() * 0.03;
                    if v > b { b = v; n = m as u8; }
                }
            }
            let n = n as usize;
            self.put_settle_d(p, n);
            // road toward the best open corner two steps away
            let (mut b, mut be) = (f32::MIN, NONE);
            for k in 0..self.t.node_deg[n] as usize {
                let (m, e) = (self.t.node_adj[n][k] as usize, self.t.node_edge[n][k]);
                if self.s.all_roads >> e & 1 == 1 { continue; }
                let mut v = 0f32;
                let mut x = self.t.nbr[m] & !(1 << n) & !self.s.blocked;
                while x != 0 { let y = x.trailing_zeros() as usize; x &= x - 1; v = v.max(self.b.node_pips[y] as f32); }
                v += self.rng.f();
                if v > b { b = v; be = e; }
            }
            if p == self.hero && road != NONE { be = std::mem::replace(&mut road, NONE); }
            if be != NONE { self.put_road_d(p, be as usize); }
            if i >= np { for &h in &self.t.node_hex[n] { if h != NONE && self.b.res[h as usize] < 5 { let r = self.b.res[h as usize] as usize; self.s.hand[p].add(r, 1); self.s.bank.sub(r, 1); self.bel.gain::<4>(p, Cards(1 << (8 * r))); } } }
        }
    }

    // ---------- self-test ----------
    pub fn check(&self) {
        let s = &self.s;
        // every cache that claims to be valid must equal a rebuild from scratch
        let mut m = *self;
        m.rebuild();
        for p in 0..s.np as usize {
            let (a, b) = (&self.d[p], &m.d[p]);
            assert!(a.pts == b.pts && a.pips == b.pips && a.ratio == b.ratio && a.rate.0 == b.rate.0 && a.inv.0 == b.inv.0 && a.on.0 == b.on.0 && a.looped == b.looped, "derived state");
            if a.val_ok { assert!(a.val == b.val, "corner values"); }
            if a.reach_ok { assert!(a.level == b.level && a.visited == b.visited, "reach"); }
        }
        for r in 0..13 { assert!(self.gain[r].0 == m.gain[r].0, "gain table"); }
        for o in 0..s.np as usize { for q in 0..s.np as usize { if o != q { self.bel.check(o, q, s.hand[q].total()); } } }
        let np = s.np as usize;
        for i in 0..5 { let h: u32 = (0..np).map(|p| s.hand[p].get(i) as u32).sum(); assert_eq!(h + s.bank.get(i) as u32, 19, "card conservation"); }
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
        let d: u32 = (0..np).map(|p| s.dev[p].total() + s.knights[p] as u32).sum();
        assert!(d + s.deck_n as u32 <= 25);
        if s.road_own != NONE { assert!(s.road_len[s.road_own as usize] >= 5 && s.road_len[..np].iter().all(|x| *x <= s.road_len[s.road_own as usize])); }
        if s.army_own != NONE { assert!(s.knights[s.army_own as usize] >= 3 && s.knights[..np].iter().all(|x| *x <= s.knights[s.army_own as usize])); }
    }
}
