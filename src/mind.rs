//! What a player knows and how they behave. Nothing in here can see another player's cards.
use crate::game::Style;
use crate::rng::Rng;
use crate::simd::*;
use std::sync::OnceLock;

/// How one person plays, apart from what they value (`Style`).
#[derive(Clone, Copy, Debug)]
pub struct Mind {
    /// share of card-counting lost every round: 0 remembers everything, 1 only guesses from the board
    pub forget: f32,
    /// size of misjudgements: 0 none, 0.4 = values off by up to 40%
    pub slip: f32,
    /// readiness to trade, 1 = average
    pub generous: f32,
    /// reluctance to help whoever is ahead, 1 = average
    pub wary: f32,
    /// how much being robbed is held against someone
    pub grudge: f32,
    /// trade offers tried per turn
    pub patience: u8,
    /// which fixed pattern of misjudged corners this person has
    pub eye: u8,
}
/// The player being advised: attentive, no slips. Also used for `Crowd::Sharp` opponents.
pub const SHARP: Mind = Mind { forget: 0.1, slip: 0.0, generous: 1.0, wary: 1.0, grudge: 0.0, patience: 2, eye: 0 };

#[derive(Clone, Copy, Debug)]
pub struct Persona { pub mind: Mind, pub style: Style }

/// Kinds of people. These are judgement calls, not measurements: see the README.
pub const KINDS: [&str; 7] = ["card counters", "casual players", "settlers", "road builders", "dev card buyers", "traders", "grudge holders"];
fn kind(k: usize) -> Persona {
    let mut s = Style::DEFAULT;
    let m = |forget, slip, generous, wary, grudge, patience| Mind { forget, slip, generous, wary, grudge, patience, eye: 0 };
    let mind = match k {
        0 => m(0.05, 0.10, 0.8, 1.4, 0.2, 2),
        1 => m(0.60, 0.45, 1.1, 0.5, 0.6, 1),
        2 => { s.settle *= 1.6; m(0.30, 0.25, 1.0, 0.9, 0.4, 2) }
        3 => { s.road *= 2.5; m(0.35, 0.25, 1.0, 0.8, 0.4, 2) }
        4 => { s.dev *= 2.2; s.army *= 1.6; m(0.30, 0.25, 0.8, 1.0, 0.4, 1) }
        5 => m(0.25, 0.20, 1.5, 0.7, 0.2, 3),
        _ => m(0.30, 0.30, 0.7, 1.2, 2.0, 1),
    };
    Persona { mind, style: s }
}
pub const POOL: usize = 64 * KINDS.len();
/// People to seat at the table: 64 variations of each kind, always the same list.
pub fn people() -> &'static [Persona] {
    static P: OnceLock<Vec<Persona>> = OnceLock::new();
    P.get_or_init(|| {
        let mut r = Rng::new(2026, 7);
        let mut wob = move |s: f32| { let mut x = -6.0; for _ in 0..12 { x += r.f(); } (s * x).exp() };
        (0..POOL).map(|i| {
            let mut p = kind(i / 64);
            let mut a = p.style.to_arr();
            for v in a.iter_mut() { *v *= wob(0.15); }
            p.style = Style::from_arr(a);
            p.mind.forget = (p.mind.forget * wob(0.3)).min(1.0);
            p.mind.slip = (p.mind.slip * wob(0.3)).min(0.8);
            p.mind.generous *= wob(0.2);
            p.mind.wary *= wob(0.2);
            p.mind.eye = (i % 64) as u8;
            p
        }).collect()
    })
}
/// Fixed patterns of over- and underrated corners, -1..1.
pub fn blur() -> &'static [[f32; 64]; 64] {
    static B: OnceLock<Box<[[f32; 64]; 64]>> = OnceLock::new();
    B.get_or_init(|| { let mut r = Rng::new(2026, 8); let mut b = Box::new([[0.0; 64]; 64]); for p in b.iter_mut() { for v in p.iter_mut() { *v = 2.0 * r.f() - 1.0; } } b })
}

/// `who` thinks `whom` holds this many of each card, on average. Totals always match the public hand size.
#[derive(Clone, Copy)]
pub struct Beliefs(pub [[F8; 4]; 4]);

#[inline(always)]
fn sum(b: &F8) -> f32 { b.0[0] + b.0[1] + b.0[2] + b.0[3] + b.0[4] }

impl Beliefs {
    pub const NONE: Beliefs = Beliefs([[F8::ZERO; 4]; 4]);

    /// Everyone sees `q` collect these cards.
    #[inline(always)]
    pub fn gain<const N: usize>(&mut self, q: usize, c: Cards) {
        let f = c.floats();
        for o in 0..N { for i in 0..8 { self.0[o][q].0[i] += f.0[i]; } }
    }
    /// Everyone sees `q` hand over these cards. If that contradicts a guess, the guess shifts to fit.
    #[inline(always)]
    pub fn spend<const N: usize>(&mut self, q: usize, c: Cards) {
        let f = c.floats();
        for o in 0..N { Self::take(&mut self.0[o][q], &f); }
    }
    #[inline(always)]
    fn take(b: &mut F8, c: &F8) {
        let mut neg = F8::ZERO;
        for i in 0..8 { let x = b.0[i] - c.0[i]; neg.0[i] = (-x).max(0.0); b.0[i] = x.max(0.0); }
        let over = sum(&neg);
        if over > 0.0 {
            let s = sum(b);
            let k = if s > over { (s - over) / s } else { 0.0 };
            for i in 0..8 { b.0[i] *= k; }
        }
    }
    /// `p` steals card `k` from `v`. Those two know which card it was; the others can only spread their guess.
    pub fn steal<const N: usize>(&mut self, p: usize, v: usize, k: usize) {
        let mut one = F8::ZERO;
        one.0[k] = 1.0;
        for o in 0..N {
            if o == p || o == v {
                Self::take(&mut self.0[o][v], &one);
                self.0[o][p].0[k] += 1.0;
            } else {
                let s = sum(&self.0[o][v]);
                if s <= 0.0 { continue; }
                for i in 0..5 { let x = self.0[o][v].0[i] / s; self.0[o][v].0[i] = (self.0[o][v].0[i] - x).max(0.0); self.0[o][p].0[i] += x; }
            }
        }
    }
    /// `q` just gave up every card of kind `k` and has `left` cards.
    pub fn emptied<const N: usize>(&mut self, q: usize, k: usize, left: u32) {
        for o in 0..N { self.0[o][q].0[k] = 0.0; Self::fit(&mut self.0[o][q], left, None); }
    }
    /// Scale a guess to the public hand size; with nothing to go on, use the income pattern.
    fn fit(b: &mut F8, total: u32, income: Option<&F8>) {
        let s = sum(b);
        if s > 1e-3 { let k = total as f32 / s; for i in 0..8 { b.0[i] *= k; } return; }
        *b = income.map_or(F8([0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0]), |x| *x);
        let s = sum(b);
        let k = if s > 0.0 { total as f32 / s } else { 0.0 };
        for i in 0..8 { b.0[i] *= k; }
    }
    /// What `o` would guess about `q` from the board alone: a hand shaped like their income.
    #[inline(always)]
    pub fn guess(income: &F8, total: u32) -> F8 {
        let mut g = F8::ZERO;
        for i in 0..5 { g.0[i] = income.0[i] + 0.02; }
        let k = total as f32 / sum(&g);
        for i in 0..5 { g.0[i] *= k; }
        g
    }
    /// Memory fades toward that guess.
    #[inline(always)]
    pub fn fade(&mut self, o: usize, q: usize, forget: f32, income: &F8, total: u32) {
        let g = Self::guess(income, total);
        let b = &mut self.0[o][q];
        for i in 0..8 { b.0[i] += forget * (g.0[i] - b.0[i]); }
    }
    pub fn check(&self, o: usize, q: usize, total: u32) {
        let b = &self.0[o][q];
        assert!(b.0.iter().all(|x| *x >= -1e-3) && (sum(b) - total as f32).abs() < 0.02 * (1.0 + total as f32), "belief {:?} does not fit {total} cards", b.0);
    }
}
