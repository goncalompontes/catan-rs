//! A real game being followed: a starting position plus a list of what happened since.
//! The state is always rebuilt by replaying the list, so undo is just removing the last line.
//! Hidden hands are tracked exactly: every combination that fits what was seen, with its probability.
//! They only branch when a card changes hands out of sight.
use crate::board::*;
use crate::game::*;
use crate::mind::SHARP;
use crate::rng::Rng;
use crate::simd::Cards;
use crate::{corner_of, side_of, Setup};

/// combinations kept before unlikely ones are thinned out
pub const CAP: usize = 6000;
pub const DEVS: [&str; 5] = ["knight", "vp", "roads", "plenty", "monopoly"];
const SETTLE_C: Cards = Cards::new(SETTLE);
const CITY_C: Cards = Cards::new(CITY);
const ROAD_C: Cards = Cards::new(ROAD);
const DEV_C: Cards = Cards::new(DEV);

/// One combination of everybody's cards and how likely it is.
#[derive(Clone, Copy)]
pub struct World { pub w: f64, pub hand: [Cards; 4] }
/// A complete guess at everything hidden, for playing on.
pub struct Guess { pub hand: [Cards; 4], pub dev: [Cards; 4] }

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Stage {
    /// opening placements done so far; true = the settlement is down, its road is not
    Draft(usize, bool),
    PreRoll,
    /// a 7 was rolled: players (bit mask) still to discard, then the robber
    Seven(u8),
    Main,
    Over(usize),
}

#[derive(Clone)]
pub struct Game<'a> {
    pub st: &'a Setup,
    pub sim: Sim<'a>,
    pub worlds: Vec<World>,
    /// your development cards, and how many unknown ones the others hold
    pub own_dev: Cards,
    pub hid: [u8; 4],
    pub stage: Stage,
    pub cur: usize,
    pub first: usize,
    pub played: [u8; 5],
    /// offers turned down this turn: (wanted, given, how many)
    pub refused: Vec<(u8, u8, u8)>,
    pub warnings: Vec<String>,
    pub events: usize,
    pub settled: usize,
    rng: Rng,
}

type Res<T> = Result<T, String>;
fn card(x: &str) -> Res<usize> { RES.iter().position(|r| *r == x).ok_or_else(|| format!("'{x}' is not a card: use {}", RES.join(", "))) }
/// "wood 2 ore 1", "wood", "wood wood ore"
pub fn cards(w: &[&str]) -> Res<Cards> {
    let mut c = Cards(0);
    let mut i = 0;
    while i < w.len() {
        let k = card(w[i])?;
        let n = match w.get(i + 1).and_then(|x| x.parse::<u8>().ok()) { Some(n) => { i += 1; n } None => 1 };
        c.add(k, n);
        i += 1;
    }
    Ok(c)
}
pub fn list(c: Cards) -> String {
    let v: Vec<String> = (0..5).filter(|i| c.get(*i) > 0).map(|i| format!("{} {}", c.get(i), RES[i])).collect();
    if v.is_empty() { "nothing".into() } else { v.join(", ") }
}
pub fn event_cards(c: Cards) -> String { (0..5).filter(|i| c.get(*i) > 0).map(|i| format!("{} {}", RES[i], c.get(i))).collect::<Vec<_>>().join(" ") }

impl<'a> Game<'a> {
    pub fn new(t: &'a Topo, st: &'a Setup) -> Game<'a> {
        let sim = Sim::new(t, &st.b, st.rules, [Style::DEFAULT; 4], st.s, 1, st.hero, &[]);
        let mut rng = Rng::new(4242, 11);
        let np = st.names.len();
        let mut worlds = vec![World { w: 1.0, hand: st.s.hand }];
        for q in 0..np { let r = sim.rate(q); for _ in 0..st.unknown[q] {
            let t: f64 = r.iter().map(|x| *x as f64 + 0.02).sum();
            let mut v = vec![];
            for w in &worlds { for k in 0..5 { let mut x = *w; x.hand[q].add(k, 1); x.w *= (r[k] as f64 + 0.02) / t; v.push(x); } }
            worlds = tidy(v, &mut rng);
        } }
        let mut hid = st.unknown_dev;
        for q in 0..np { if q != st.hero { hid[q] += st.s.dev[q].total() as u8; } }
        let mut played = st.played;
        played[KNIGHT] = st.s.knights.iter().sum();
        let settled: usize = (0..np).map(|p| (st.s.sett[p] | st.s.city[p]).count_ones() as usize).sum();
        let roads = st.s.all_roads.count_ones() as usize;
        let stage = if settled < 2 * np || roads < settled { Stage::Draft(if roads < settled { settled - 1 } else { settled }, roads < settled) } else if st.rolled { Stage::Main } else { Stage::PreRoll };
        let mut g = Game { st, sim, worlds, own_dev: st.s.dev[st.hero], hid, stage, cur: st.first, first: st.first, played, refused: vec![], warnings: vec![], events: 0, settled, rng };
        if let Stage::Draft(k, _) = g.stage { g.cur = g.drafter(k.min(2 * np - 1)); }
        g.sync();
        g
    }
    pub fn np(&self) -> usize { self.st.names.len() }
    pub fn name(&self, p: usize) -> &str { &self.st.names[p] }
    pub fn hero(&self) -> usize { self.st.hero }
    pub fn hand(&self, p: usize) -> Cards { self.worlds[0].hand[p] }
    /// Exact for you; for the others only the total means anything.
    pub fn dev(&self, p: usize) -> Cards { if p == self.hero() { self.own_dev } else { Cards(self.hid[p] as u64) } }
    pub fn drafter(&self, k: usize) -> usize { let np = self.np(); (self.first + if k < np { k } else { 2 * np - 1 - k }) % np }
    /// Public points plus, for you, your own hidden ones.
    pub fn points(&self, p: usize) -> u8 { self.sim.vis(p) + if p == self.hero() { self.dev(p).get(VPC) } else { 0 } }
    pub fn mean(&self, p: usize) -> [f32; 5] { let mut m = [0.0; 5]; for w in &self.worlds { for i in 0..5 { m[i] += w.w as f32 * w.hand[p].get(i) as f32; } } m }

    /// The public copy follows the first world; only its totals are meaningful for opponents.
    fn sync(&mut self) {
        self.sim.s.hand = self.worlds[0].hand;
        for p in 0..self.np() { self.sim.s.dev[p] = self.dev(p); }
        self.sim.s.bank = self.bank(&self.worlds[0].hand);
        self.sim.s.deck_n = 25 - self.played.iter().sum::<u8>() - (0..self.np()).map(|p| self.dev(p).total() as u8).sum::<u8>();
        self.sim.mind[self.hero()] = SHARP;
    }
    pub fn bank(&self, hand: &[Cards; 4]) -> Cards {
        let mut b = Cards(0);
        for i in 0..5 { b.add(i, 19u8.saturating_sub((0..self.np()).map(|p| hand[p].get(i)).sum())); }
        b
    }
    /// Development cards you have not seen: in the deck or in other hands.
    pub fn unseen(&self) -> [u8; 5] {
        let mut l = [0; 5];
        for i in 0..5 { l[i] = DEV_FULL[i].saturating_sub(self.played[i] + self.own_dev.get(i)); }
        l
    }
    /// `n` complete guesses, spread over the possibilities in proportion to their probability.
    pub fn guesses(&self, n: usize) -> Vec<Guess> {
        let mut r = Rng::new(self.events as u64, 13);
        let pool = Cards::new(self.unseen());
        let (mut k, mut acc) = (0, self.worlds[0].w);
        let mut v: Vec<Guess> = (0..n).map(|i| {
            let u = (i as f64 + 0.5) / n as f64;
            while acc < u && k + 1 < self.worlds.len() { k += 1; acc += self.worlds[k].w; }
            let mut left = pool;
            let mut dev = [Cards(0); 4];
            dev[self.hero()] = self.own_dev;
            for q in 0..self.np() { if q != self.hero() { for _ in 0..self.hid[q] { if left.0 == 0 { break; } let x = nth(left, r.below(left.total())); left.sub(x, 1); dev[q].add(x, 1); } } }
            Guess { hand: self.worlds[k].hand, dev }
        }).collect();
        for i in (1..v.len()).rev() { let j = r.below(i as u32 + 1) as usize; v.swap(i, j); }
        v
    }

    // ---------- what the players can hold ----------
    /// Bayes: reweigh every combination by how well it fits. False if none does.
    fn weigh(&mut self, fit: impl Fn(&World) -> f32) -> bool {
        let f: Vec<f64> = self.worlds.iter().map(|w| w.w * fit(w) as f64).collect();
        let sum: f64 = f.iter().sum();
        if sum <= 1e-12 { return false; }
        for (w, x) in self.worlds.iter_mut().zip(&f) { w.w = x / sum; }
        self.worlds.retain(|w| w.w > 0.0);
        true
    }
    fn tidy(&mut self) { let v = std::mem::take(&mut self.worlds); self.worlds = tidy(v, &mut self.rng); }
    /// `q` showed that they hold these cards.
    fn must_have(&mut self, q: usize, c: Cards) -> Res<()> {
        let total = self.hand(q).total();
        if q == self.hero() {
            if !self.hand(q).has(c) { return Err(format!("your saved hand is {}, which does not cover {}. If that is wrong, correct it first: fix hand {} wood 1 ...", list(self.hand(q)), list(c), self.name(q))); }
            return Ok(());
        }
        if total < c.total() { return Err(format!("{} only has {total} cards on record, but this needs {}. An event is probably missing; or correct the count: fix hand {} <count>", self.name(q), c.total(), self.name(q))); }
        if !self.weigh(|w| w.hand[q].has(c) as u8 as f32) {
            self.warnings.push(format!("{} should not have been able to pay {}: an earlier event may be missing", self.name(q), list(c)));
            for w in self.worlds.iter_mut() {
                let miss = c.minus(w.hand[q]);
                let mut n = miss.total();
                w.hand[q].0 += miss.0;
                while n > 0 { let extra = w.hand[q].minus(c); let k = nth(extra, self.rng.below(extra.total())); w.hand[q].sub(k, 1); n -= 1; }
            }
        }
        Ok(())
    }
    fn spend(&mut self, q: usize, c: Cards) -> Res<()> { self.must_have(q, c)?; for w in self.worlds.iter_mut() { w.hand[q].0 -= c.0; } Ok(()) }
    fn gain(&mut self, q: usize, c: Cards) { for w in self.worlds.iter_mut() { w.hand[q].0 += c.0; } }
    fn draw(&mut self, q: usize, known: Option<usize>) { if q == self.hero() { if let Some(k) = known { self.own_dev.add(k, 1); } } else { self.hid[q] += 1; } }
    fn reveal(&mut self, q: usize, k: usize) -> Res<()> {
        if self.dev(q).total() == 0 { return Err(format!("{} has no development cards on record", self.name(q))); }
        if q == self.hero() {
            if self.dev(q).get(k) == 0 { return Err(format!("you have no {} card on record. If you do: fix dev {} {} 1", DEVS[k], self.name(q), DEVS[k])); }
            if self.dev(q).get(k) <= self.sim.s.fresh.get(k) { return Err(format!("that {} card was bought this turn, so it cannot be played yet", DEVS[k])); }
        }
        if self.sim.s.dev_used { return Err("only one development card can be played per turn".into()); }
        if q == self.hero() { self.own_dev.sub(k, 1); } else { self.hid[q] -= 1; }
        self.played[k] += 1;
        self.sim.s.dev_used = true;
        Ok(())
    }

    // ---------- events ----------
    fn who(&self, x: &str) -> Res<usize> { self.st.names.iter().position(|n| n == x).ok_or_else(|| format!("unknown player '{x}': the players are {}", self.st.names.join(", "))) }
    pub fn hex(&self, x: &str) -> Res<usize> {
        if let Ok(h) = x.parse::<usize>() { return if h < NH { Ok(h) } else { Err(format!("hexes are numbered 0 to 18, not {h}")) }; }
        let v: Vec<usize> = (0..NH).filter(|h| self.st.b.hex_name(*h).replace(' ', "") == x).collect();
        match v.len() { 1 => Ok(v[0]), 0 => Err(format!("no hex called '{x}'")), _ => Err(format!("two hexes are called '{x}': use the number, {v:?}")) }
    }
    fn robber(&mut self, w: &[&str]) -> Res<()> {
        let h = self.hex(w.first().ok_or("say where the robber went: robber <hex> [steal <player> [card]]")?)?;
        if h == self.sim.s.robber as usize { return Err("the robber must move to a different hex".into()); }
        let old = self.sim.s.robber;
        self.sim.s.robber = h as u8;
        let r = self.steal(&w[1..], h);
        if r.is_err() { self.sim.s.robber = old; }
        r
    }
    fn steal(&mut self, w: &[&str], h: usize) -> Res<()> {
        let p = self.cur;
        if w.is_empty() || w.get(1) == Some(&"nobody") {
            if let Some(q) = (0..self.np()).find(|q| *q != p && self.sim.touches(*q, h) && self.hand(*q).total() > 0) { if w.is_empty() { return Err(format!("{} is on that hex: add 'steal {}' (or 'steal nobody')", self.name(q), self.name(q))); } }
            return Ok(());
        }
        if w[0] != "steal" || w.len() < 2 { return Err("write: robber <hex> steal <player> [card]".into()); }
        let v = self.who(w[1])?;
        if v == p { return Err("a player cannot rob themselves".into()); }
        if !self.sim.touches(v, h) { return Err(format!("{} has no building on {}", self.name(v), self.st.b.hex_name(h))); }
        if self.hand(v).total() == 0 { return Err(format!("{} has no cards on record. Write 'steal nobody', or fix the count first", self.name(v))); }
        let me = self.hero();
        match w.get(2) {
            Some(c) => {
                let k = card(c)?;
                let one = Cards(1 << (8 * k));
                if v == me { self.spend(v, one)?; } else {
                    self.weigh(|x| x.hand[v].get(k) as f32 / x.hand[v].total().max(1) as f32);
                    self.spend(v, one)?;
                }
                self.gain(p, one);
            }
            None if p == me || v == me => return Err(format!("which card was it? Add it: robber {h} steal {} <card>", w[1])),
            None => {
                let mut o = vec![];
                for x in &self.worlds { let n = x.hand[v].total() as f64; for k in 0..5 { let c = x.hand[v].get(k); if c > 0 { let mut y = *x; y.w *= c as f64 / n; y.hand[v].sub(k, 1); y.hand[p].add(k, 1); o.push(y); } } }
                self.worlds = o;
            }
        }
        Ok(())
    }
    fn need(&self, s: Stage, what: &str) -> Res<()> {
        if self.stage == s { return Ok(()); }
        Err(match self.stage {
            Stage::PreRoll => format!("{} has not rolled yet, so cannot {what}", self.name(self.cur)),
            Stage::Seven(m) if m != 0 => format!("after the 7, still to discard: {}", (0..self.np()).filter(|p| m >> p & 1 == 1).map(|p| self.name(p)).collect::<Vec<_>>().join(", ")),
            Stage::Seven(_) => format!("after the 7, {} has to move the robber first", self.name(self.cur)),
            Stage::Main => format!("{} has already rolled this turn", self.name(self.cur)),
            Stage::Draft(..) => format!("the opening placements are not finished: {} is next", self.name(self.cur)),
            Stage::Over(p) => format!("the game is over: {} won", self.name(p)),
        })
    }
    fn end(&mut self) { self.cur = (self.cur + 1) % self.np(); self.stage = Stage::PreRoll; self.sim.s.fresh = Cards(0); self.sim.s.dev_used = false; self.sim.offers = 0; self.refused.clear(); }

    /// Applies one line of the log.
    pub fn apply(&mut self, line: &str) -> Res<()> {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() { return Ok(()); }
        let mut w: Vec<&str> = line.split_whitespace().collect();
        if w[0] == "note" { return Ok(()); }
        // an optional name in front says whose turn it is, and ends the previous turn when that is obvious
        if let Some(p) = self.st.names.iter().position(|n| n == w[0]) {
            if p != self.cur {
                if self.stage == Stage::Main && p == (self.cur + 1) % self.np() { self.end(); }
                else { return Err(format!("it is {}'s turn, not {}'s", self.name(self.cur), self.name(p))); }
            }
            w.remove(0);
            if w.is_empty() { return Err("nothing after the player's name".into()); }
        }
        let p = self.cur;
        let arg = |i: usize| w.get(i).copied().ok_or_else(|| format!("'{line}' is incomplete"));
        let t = self.sim.t;
        match w[0] {
            "roll" => {
                self.need(Stage::PreRoll, "roll")?;
                let r: usize = if w.len() == 3 { arg(1)?.parse::<usize>().unwrap_or(0) + arg(2)?.parse::<usize>().unwrap_or(0) } else { arg(1)?.parse().unwrap_or(0) };
                if !(2..=12).contains(&r) { return Err("a roll is a number from 2 to 12".into()); }
                if r == 7 {
                    let mut m = 0;
                    for q in 0..self.np() { if self.hand(q).total() > 7 { m |= 1 << q; } }
                    self.stage = Stage::Seven(m);
                } else {
                    // the bank rule: when a card runs short nobody gets it, unless only one player is due
                    let mut g: Vec<Cards> = (0..self.np()).map(|q| self.sim.income(q, r)).collect();
                    let left = self.bank(&self.worlds[0].hand);
                    for k in 0..5 {
                        let sum: u32 = g.iter().map(|c| c.get(k) as u32).sum();
                        if sum > left.get(k) as u32 {
                            let many = g.iter().filter(|c| c.get(k) > 0).count() > 1;
                            for c in g.iter_mut() { let n = c.get(k); c.sub(k, n - if many { 0 } else { n.min(left.get(k)) }); }
                            self.warnings.push(format!("the bank may have run out of {}: check who got some", RES[k]));
                        }
                    }
                    for q in 0..self.np() { self.gain(q, g[q]); }
                    self.stage = Stage::Main;
                }
            }
            "discard" => {
                let q = self.who(arg(1)?)?;
                let Stage::Seven(m) = self.stage else { return Err("nobody has to discard now".into()) };
                if m >> q & 1 == 0 { return Err(format!("{} does not have to discard", self.name(q))); }
                let n = self.hand(q).total() / 2;
                if arg(2)?.starts_with('?') {
                    if q == self.hero() { return Err("say which cards you discarded".into()); }
                    self.lose(q, n);
                } else {
                    let c = cards(&w[2..])?;
                    if c.total() != n { return Err(format!("{} has to discard exactly {n} cards", self.name(q))); }
                    self.spend(q, c)?;
                }
                self.stage = Stage::Seven(m & !(1 << q));
            }
            "robber" => {
                let Stage::Seven(m) = self.stage else { return Err("the robber only moves after a 7 or a knight (write: play knight <hex> steal <player>)".into()) };
                if m >> self.hero() & 1 == 1 { return Err(format!("you have to discard {} cards first: discard {} wood 1 ...", self.hand(self.hero()).total() / 2, self.name(self.hero()))); }
                for q in 0..self.np() { if m >> q & 1 == 1 { let n = self.hand(q).total() / 2; self.lose(q, n); self.warnings.push(format!("{} discarded {n} cards without saying which", self.name(q))); } }
                self.stage = Stage::Seven(0);
                self.robber(&w[1..])?;
                self.stage = Stage::Main;
            }
            "settle" | "road" if matches!(self.stage, Stage::Draft(..)) => {
                let Stage::Draft(k, down) = self.stage else { unreachable!() };
                if w[0] == "settle" {
                    if down { return Err(format!("{} still has to place the road of the last settlement", self.name(p))); }
                    let n = corner_of(t, arg(1)?)?;
                    if self.sim.s.blocked >> n & 1 == 1 { return Err("that corner is taken or too close to another settlement".into()); }
                    self.sim.put_settle_d(p, n);
                    if k >= self.np() { let mut c = Cards(0); for &h in &t.node_hex[n] { if h != NONE && self.st.b.res[h as usize] < 5 { c.add(self.st.b.res[h as usize] as usize, 1); } } self.gain(p, c); }
                    self.settled = n;
                    self.stage = Stage::Draft(k, true);
                    if let Some(r) = w.iter().position(|x| *x == "road") { let e = format!("road {}", w.get(r + 1).ok_or("which road?")?); return self.apply(&e); }
                } else {
                    if !down { return Err("place the settlement first".into()); }
                    let e = side_of(t, arg(1)?)?;
                    if self.sim.s.all_roads >> e & 1 == 1 || self.sim.open_sides(p) >> e & 1 == 0 { return Err("that road does not touch the new settlement, or the side is taken".into()); }
                    self.sim.put_road_d(p, e);
                    if k + 1 == 2 * self.np() { self.stage = Stage::PreRoll; self.cur = self.first; } else { self.stage = Stage::Draft(k + 1, false); self.cur = self.drafter(k + 1); }
                }
            }
            "build" | "settle" | "city" | "road" => {
                let (what, at) = if w[0] == "build" { (arg(1)?, arg(2)?) } else { (w[0], arg(1)?) };
                self.need(Stage::Main, "build")?;
                match what {
                    "road" => {
                        let e = side_of(t, at)?;
                        if self.sim.s.roads[p].count_ones() >= 15 { return Err("no roads left".into()); }
                        if self.sim.open_sides(p) >> e & 1 == 0 { return Err(format!("{} cannot build a road there: it is taken or not connected", self.name(p))); }
                        self.spend(p, ROAD_C)?;
                        self.sim.put_road_d(p, e);
                    }
                    "settle" | "settlement" => {
                        let n = corner_of(t, at)?;
                        if self.sim.s.sett[p].count_ones() >= 5 { return Err("no settlements left: upgrade one to a city first".into()); }
                        if self.sim.s.blocked >> n & 1 == 1 { return Err("that corner is taken or too close to another settlement".into()); }
                        if self.sim.open_corners(p) >> n & 1 == 0 { return Err(format!("{} has no road to that corner", self.name(p))); }
                        self.spend(p, SETTLE_C)?;
                        self.sim.put_settle_d(p, n);
                    }
                    "city" => {
                        let n = corner_of(t, at)?;
                        if self.sim.s.sett[p] >> n & 1 == 0 { return Err(format!("{} has no settlement there to upgrade", self.name(p))); }
                        if self.sim.s.city[p].count_ones() >= 4 { return Err("no cities left".into()); }
                        self.spend(p, CITY_C)?;
                        self.sim.upgrade(p, n);
                    }
                    x => return Err(format!("cannot build '{x}': use road, settle or city")),
                }
            }
            "buy" => {
                self.need(Stage::Main, "buy")?;
                if self.sim.s.deck_n == 0 { return Err("no development cards left".into()); }
                let known = match w.get(1) { Some(x) => Some(DEVS.iter().position(|d| d == x).ok_or_else(|| format!("development cards are {}", DEVS.join(", ")))?), None => None };
                if p == self.hero() && known.is_none() { return Err(format!("which card did you get? buy {}", DEVS.join(" | buy "))); }
                self.spend(p, DEV_C)?;
                self.draw(p, known);
                self.sim.s.fresh.add(known.unwrap_or(0), 1);
            }
            "play" => {
                if !matches!(self.stage, Stage::Main | Stage::PreRoll) { return self.need(Stage::Main, "play a card"); }
                match arg(1)? {
                    "knight" => {
                        let h = self.hex(arg(2)?)?;
                        if h == self.sim.s.robber as usize { return Err("the robber must move to a different hex".into()); }
                        self.reveal(p, KNIGHT)?;
                        self.sync();
                        self.sim.s.dev[p].add(KNIGHT, 1);
                        self.sim.count_knight(p);
                        self.robber(&w[2..])?;
                    }
                    "monopoly" => {
                        let k = card(arg(2)?)?;
                        self.reveal(p, MONO)?;
                        // counts, if someone gave them: play monopoly wood red 2 yellow 1
                        for c in w[3..].chunks(2) { if let [q, n] = c { let q = self.who(q)?; let n: u8 = n.parse().map_err(|_| "a count was expected after the player")?; if q != self.hero() && !self.weigh(|x| (x.hand[q].get(k) == n) as u8 as f32) { for x in self.worlds.iter_mut() { set(&mut x.hand[q], k, n); } } } }
                        let np = self.np();
                        for x in self.worlds.iter_mut() { let mut s = 0; for q in 0..np { if q != p { let n = x.hand[q].get(k); x.hand[q].sub(k, n); s += n; } } x.hand[p].add(k, s); }
                        let n = self.hand(p).total();
                        if self.worlds.iter().any(|x| (0..np).any(|q| x.hand[q].total() != self.hand(q).total())) || self.hand(p).total() != n {
                            // hand sizes are public, so the worlds must agree on them
                            let sizes = self.sizes();
                            if w.len() > 3 || !self.agree(&sizes) { return Err("say how many each player gave: play monopoly wood red 2 yellow 1".into()); }
                        }
                    }
                    "plenty" => { let c = cards(&w[2..])?; if c.total() != 2 { return Err("name two cards: play plenty wood ore".into()); } self.reveal(p, YOP)?; self.gain(p, c); }
                    "roads" => {
                        let mut es = vec![];
                        for x in &w[2..] { es.push(side_of(t, x)?); }
                        if es.is_empty() || es.len() > 2 { return Err("name the two sides: play roads 7:S 7:SE".into()); }
                        self.reveal(p, RB)?;
                        for e in es { if self.sim.open_sides(p) >> e & 1 == 0 { return Err("one of those roads is taken or not connected".into()); } self.sim.put_road_d(p, e); }
                    }
                    x => return Err(format!("cannot play '{x}': use knight, monopoly, plenty or roads")),
                }
            }
            "trade" => {
                self.need(Stage::Main, "trade")?;
                let q = self.who(arg(1)?)?;
                if q == p { return Err("name the other player: trade <player> give <cards> get <cards>".into()); }
                let (give, get) = give_get(&w[2..])?;
                self.must_have(p, give)?; self.must_have(q, get)?;
                self.spend(p, give)?; self.spend(q, get)?;
                self.gain(p, get); self.gain(q, give);
            }
            "refused" => { self.need(Stage::Main, "trade")?; let (give, get) = give_get(&w[1..])?; self.sim.offers += 1; self.refused.push((nth(get, 0) as u8, nth(give, 0) as u8, give.total() as u8)); }
            "bank" => {
                self.need(Stage::Main, "trade")?;
                let (give, get) = give_get(&w[1..])?;
                let r = self.sim.ratio(p);
                let sales: u32 = (0..5).map(|i| (give.get(i) / r[i]) as u32).sum();
                if (0..5).any(|i| give.get(i) % r[i] != 0) || sales != get.total() { return Err(format!("{}'s rates are {}", self.name(p), (0..5).map(|i| format!("{} {}:1", RES[i], r[i])).collect::<Vec<_>>().join(", "))); }
                self.spend(p, give)?; self.gain(p, get);
            }
            "end" => { self.need(Stage::Main, "end the turn")?; self.end(); }
            "fix" => {
                // corrections, for when the table and the record disagree
                match arg(1)? {
                    "hand" => {
                        let q = self.who(arg(2)?)?;
                        if let Ok(n) = arg(3)?.trim_start_matches('?').parse::<u32>() {
                            if q == self.hero() { return Err("give your exact cards: fix hand blue wood 1 ore 2".into()); }
                            let have = self.hand(q).total();
                            if n < have { self.lose(q, have - n); }
                            let r = self.sim.rate(q);
                            let mut g = self.rng;
                            for x in self.worlds.iter_mut() { for _ in have..n { x.hand[q].add(pick(&r, &mut g), 1); } }
                            self.rng = g;
                        } else { let c = if arg(3)? == "empty" { Cards(0) } else { cards(&w[3..])? }; for x in self.worlds.iter_mut() { x.hand[q] = c; } }
                    }
                    "dev" => {
                        let q = self.who(arg(2)?)?;
                        if q == self.hero() { self.own_dev = Cards(0); } else { self.hid[q] = 0; }
                        if let Ok(n) = arg(3)?.trim_start_matches('?').parse::<u32>() { for _ in 0..n { self.draw(q, None); } }
                        else if arg(3)? != "empty" { for c in w[3..].chunks(2) { let k = DEVS.iter().position(|d| *d == c[0]).ok_or("unknown development card")?; for _ in 0..c.get(1).and_then(|x| x.parse().ok()).unwrap_or(1) { self.draw(q, Some(k)); } } }
                    }
                    "turn" => { self.cur = self.who(arg(2)?)?; self.stage = if w.get(3) == Some(&"rolled") { Stage::Main } else { Stage::PreRoll }; self.sim.s.fresh = Cards(0); self.sim.s.dev_used = false; self.refused.clear(); }
                    "robber" => self.sim.s.robber = self.hex(arg(2)?)? as u8,
                    "road" => { let q = self.who(arg(2)?)?; let e = side_of(t, arg(3)?)?; if self.sim.s.all_roads >> e & 1 == 1 { return Err("there is already a road there".into()); } self.sim.put_road_d(q, e); }
                    "settle" => { let q = self.who(arg(2)?)?; let n = corner_of(t, arg(3)?)?; if self.sim.s.occ >> n & 1 == 1 { return Err("there is already a building there".into()); } self.sim.put_settle_d(q, n); }
                    "city" => { let q = self.who(arg(2)?)?; let n = corner_of(t, arg(3)?)?; if self.sim.s.sett[q] >> n & 1 == 0 { return Err("there is no settlement of theirs there".into()); } self.sim.upgrade(q, n); }
                    x => return Err(format!("cannot fix '{x}': use hand, dev, turn, robber, road, settle or city")),
                }
            }
            x => return Err(format!("unknown event '{x}'. Events: roll, discard, robber, build, buy, play, trade, refused, bank, end, fix, note")),
        }
        // there are only 19 of each card in the box
        let np = self.np();
        self.weigh(|w| (0..5).all(|i| (0..np).map(|q| w.hand[q].get(i) as u32).sum::<u32>() <= 19) as u8 as f32);
        self.tidy();
        self.sync();
        self.sim.rebuild();
        self.events += 1;
        let c = self.cur;
        if !matches!(self.stage, Stage::Draft(..)) && self.points(c) >= self.st.rules.vp_to_win { self.stage = Stage::Over(c); }
        Ok(())
    }
    fn sizes(&self) -> Vec<Vec<u32>> { self.worlds.iter().map(|x| (0..self.np()).map(|q| x.hand[q].total()).collect()).collect() }
    /// After an unspecified monopoly: keep the most common outcome.
    fn agree(&mut self, sizes: &[Vec<u32>]) -> bool {
        let mut best: (usize, &Vec<u32>) = (0, &sizes[0]);
        for s in sizes { let n = sizes.iter().filter(|x| *x == s).count(); if n > best.0 { best = (n, s); } }
        let keep = best.1.clone();
        let np = self.np();
        self.warnings.push("monopoly without counts: assumed the likeliest numbers, check the hand sizes".into());
        self.weigh(|x| (0..np).all(|q| x.hand[q].total() == keep[q]) as u8 as f32)
    }
    /// `q` lost `n` cards nobody named. People throw away what they have most of.
    fn lose(&mut self, q: usize, n: u32) {
        let mut g = self.rng;
        for x in self.worlds.iter_mut() { for _ in 0..n { let k = (0..5).max_by_key(|i| x.hand[q].get(*i) as u32 * 8 + if x.hand[q].get(*i) > 0 { 1 + g.below(12) } else { 0 }).unwrap(); if x.hand[q].get(k) > 0 { x.hand[q].sub(k, 1); } } }
        self.rng = g;
    }
    /// Only for advice on an offer: suppose `q` really has these cards.
    pub fn suppose(&mut self, q: usize, c: Cards) -> Res<()> { self.must_have(q, c) }
}

/// Merge equal combinations, normalise, and if there are still too many keep a fair sample.
fn tidy(mut v: Vec<World>, r: &mut Rng) -> Vec<World> {
    v.sort_unstable_by_key(|w| w.hand.map(|c| c.0));
    v.dedup_by(|b, a| { let same = a.hand == b.hand; if same { a.w += b.w; } same });
    let sum: f64 = v.iter().map(|w| w.w).sum();
    for w in v.iter_mut() { w.w /= sum; }
    if v.len() > CAP {
        // likely ones stay as they are; the rest are drawn in proportion to their probability
        v.sort_unstable_by(|a, b| b.w.partial_cmp(&a.w).unwrap());
        let rest = v.split_off(CAP / 2);
        let mass: f64 = rest.iter().map(|w| w.w).sum();
        let step = mass / (CAP / 2) as f64;
        let mut u = r.f() as f64 * step;
        let mut acc = 0.0;
        for w in rest { acc += w.w; let mut n = 0; while u < acc { n += 1; u += step; } if n > 0 { v.push(World { w: n as f64 * step, ..w }); } }
        v.sort_unstable_by_key(|w| w.hand.map(|c| c.0));
        let sum: f64 = v.iter().map(|w| w.w).sum();
        for w in v.iter_mut() { w.w /= sum; }
    }
    v
}
fn set(h: &mut Cards, k: usize, n: u8) { let old = h.get(k); h.sub(k, old); h.add(k, n); }
fn give_get(w: &[&str]) -> Res<(Cards, Cards)> {
    let i = w.iter().position(|x| *x == "give" || *x == "gives"); let j = w.iter().position(|x| *x == "get" || *x == "wants" || *x == "for");
    match (i, j) { (Some(i), Some(j)) if i < j => { let r = (cards(&w[i + 1..j])?, cards(&w[j + 1..])?); if r.0 .0 == 0 || r.1 .0 == 0 { Err("both sides of a trade need cards".into()) } else { Ok(r) } } _ => Err("write: give <cards> get <cards>, for example give sheep 1 get wood 1".into()) }
}
pub fn parse_offer(w: &[&str]) -> Res<(Cards, Cards)> { give_get(w) }
/// The kind of the n-th card when the cards are laid out in order.
fn nth(c: Cards, n: u32) -> usize { let mut n = n; for i in 0..5 { let k = c.get(i) as u32; if n < k { return i; } n -= k; } (0..5).rev().find(|i| c.get(*i) > 0).unwrap_or(0) }
fn pick(r: &[f32; 5], g: &mut Rng) -> usize { let t: f32 = r.iter().sum::<f32>() + 0.1; let mut x = g.f() * t; for i in 0..5 { let v = r[i] + 0.02; if x < v { return i; } x -= v; } 4 }

/// Reads a game file: the position, a line `log`, then one event per line.
pub fn split(txt: &str) -> (String, Vec<String>) {
    let mut head = String::new();
    let mut log = vec![];
    let mut on = false;
    for l in txt.lines() { if l.trim() == "log" { on = true; } else if on { if !l.trim().is_empty() { log.push(l.trim().to_string()); } } else { head += l; head += "\n"; } }
    (head, log)
}
pub fn replay<'a>(t: &'a Topo, st: &'a Setup, log: &[String]) -> Res<Game<'a>> {
    let mut g = Game::new(t, st);
    for (i, l) in log.iter().enumerate() { g.apply(l).map_err(|e| format!("event {} ({l}): {e}", i + 1))?; }
    Ok(g)
}
