//! Dress rehearsal: a hidden referee plays real games against the bots and tells the advisor only what
//! a player at the table would see, as log lines. Checks the records after every event and counts wins.
use crate::advise::*;
use crate::board::*;
use crate::game::*;
use crate::live::*;
use crate::mind::*;
use crate::rng::Rng;
use crate::simd::Cards;
use crate::{random_setup, Setup};

pub struct Tally { pub games: usize, pub wins: usize, pub events: usize, pub rounds: usize, pub asked: usize, pub logs: Vec<String>, pub sure: f64, pub sure_n: usize }

/// `think`: seconds per decision for the advised player; 0 = let the ordinary bot play that seat.
pub fn rehearse(t: &Topo, games: usize, np: usize, think: f64, seed0: u64) -> Tally {
    let mut y = Tally { games, wins: 0, events: 0, rounds: 0, asked: 0, logs: vec![], sure: 0.0, sure_n: 0 };
    for k in 0..games {
        let seed = seed0 + k as u64;
        let mut st: Setup = random_setup(t, seed, np);
        st.hero = seed as usize % np;
        let (w, log, rounds, asked) = one(t, &st, seed, think, &mut y);
        y.wins += (w == st.hero) as usize;
        if think > 0.0 { eprintln!("game {seed} {} after {rounds} rounds, {asked} questions; {} of {} won", if w == st.hero { "won" } else { "lost" }, y.wins, k + 1); }
        y.events += log.len();
        y.rounds += rounds;
        y.asked += asked;
        // the saved file alone must give the same game back
        let again = replay(t, &st, &log).unwrap_or_else(|e| panic!("replay failed: {e}"));
        assert!(again.stage == Stage::Over(w), "replay ends differently");
        if k == 0 { y.logs = log; }
    }
    y
}

fn one(t: &Topo, st: &Setup, seed: u64, think: f64, y: &mut Tally) -> (usize, Vec<String>, usize, usize) {
    let np = st.names.len();
    let h = st.hero;
    let mut r = Rng::new(seed, 21);
    // the truth
    let mut m = Sim::new(t, &st.b, st.rules, [Style::DEFAULT; 4], st.s, seed, h, &[]);
    for q in 0..np { if q != h { m.sit(q, &people()[r.below(POOL as u32) as usize]); } }
    // the record
    let mut g = Game::new(t, st);
    let mut log: Vec<String> = vec![];
    let (mut rounds, mut asked) = (0, 0);
    macro_rules! tell { ($e:expr) => {{ let e: String = $e; g.apply(&e).unwrap_or_else(|x| panic!("game {seed}, event {} '{e}': {x}", log.len() + 1)); log.push(e); }} }
    let ask = |g: &Game, asked: &mut usize| -> Option<Choice> {
        if think <= 0.0 { return None; }
        if !matches!(g.stage, Stage::Draft(..)) { let m = moves(&mut g.clone()); if m.len() == 1 { return Some(Choice { mv: m[0], extra: NONE, plan: 0, win: 0.0, gap: 0.0, se: 0.0 }); } }
        *asked += 1;
        let tb = Table::new(g);
        let plans = tb.plans(g, think * 0.35);
        best(g, &plans, think * 0.65).into_iter().next()
    };
    loop {
        let p = g.cur;
        match g.stage {
            Stage::Over(w) => return (w, log, rounds, asked),
            Stage::Draft(k, down) => {
                assert!(!down);
                let before = m.s;
                let pick = if p == h { ask(&g, &mut asked) } else { None };
                match pick { Some(Choice { mv: Move::Settle(n), extra, .. }) => m.draft_one(g.first, k, n, extra), _ => m.draft_one(g.first, k, NONE, NONE) }
                let n = (m.s.occ & !before.occ).trailing_zeros() as usize;
                let e = (m.s.all_roads & !before.all_roads).trailing_zeros() as usize;
                tell!(format!("{} settle {} road {}", st.names[p], corner_code(t, n), side_code(t, e)));
            }
            Stage::PreRoll => {
                if p == g.first { rounds += 1; }
                assert!(rounds < 200, "game {seed} does not end");
                if !m.s.dev_used {
                    let own = m.s.dev[p].get(KNIGHT) > 0;
                    let mv = if !own { None } else if p == h && think > 0.0 { ask(&g, &mut asked).map(|c| c.mv) } else { let (x, v) = m.policy_robber(p); Some(Move::Knight(x, v)) };
                    if let Some(mv @ Move::Knight(x, v)) = mv { let s = steal(&mut m, p, mv, v, h, st); tell!(format!("play knight {x}{s}")); check(&m, &g, y); continue; }
                }
                let n = m.dice.dice();
                tell!(format!("{} roll {n}", st.names[p]));
                if n != 7 { m.produce_d(n); }
            }
            Stage::Seven(mask) if mask != 0 => {
                let q = if mask >> h & 1 == 1 { h } else { mask.trailing_zeros() as usize };
                let c = match if q == h { ask(&g, &mut asked).map(|c| c.mv) } else { None } {
                    Some(mv @ Move::Discard(c)) => { m.make(q, mv); c }
                    _ => { let old = m.s.hand[q]; m.bot_discard(q); Cards(old.0 - m.s.hand[q].0) }
                };
                tell!(format!("discard {} {}", st.names[q], event_cards(c)));
            }
            Stage::Seven(_) => {
                let mv = match if p == h { ask(&g, &mut asked).map(|c| c.mv) } else { None } { Some(x) => x, None => { let (x, v) = m.policy_robber(p); Move::Robber(x, v) } };
                let Move::Robber(x, v) = mv else { panic!("expected a robber move") };
                let s = steal(&mut m, p, mv, v, h, st);
                tell!(format!("robber {x}{s}"));
            }
            Stage::Main => {
                let mv = match if p == h { ask(&g, &mut asked) } else { None } { Some(c) => c.mv, None => if m.offers >= 4 { m.policy_without_offers(p) } else { m.policy_move(p) } };
                match mv {
                    Move::End => { tell!("end".into()); m.s.fresh = Cards(0); m.s.dev_used = false; m.offers = 0; }
                    Move::Offer(want, give, n) => {
                        let before = m.s.hand;
                        m.make(p, mv);
                        match (0..np).find(|q| *q != p && m.s.hand[*q] != before[*q]) {
                            Some(q) => tell!(format!("trade {} give {} {n} get {} 1", st.names[q], RES[give as usize], RES[want as usize])),
                            None => tell!(format!("refused give {} {n} get {} 1", RES[give as usize], RES[want as usize])),
                        }
                    }
                    Move::Knight(x, v) => { let s = steal(&mut m, p, mv, v, h, st); tell!(format!("play knight {x}{s}")); }
                    Move::Buy => { let old = m.s.dev[p]; m.make(p, mv); let k = (0..5).find(|i| m.s.dev[p].get(*i) > old.get(*i)).unwrap(); tell!(if p == h { format!("buy {}", DEVS[k]) } else { "buy".into() }); }
                    Move::Monopoly(k) => { let old = m.s.hand; m.make(p, mv); tell!(format!("play monopoly {}{}", RES[k as usize], (0..np).filter(|q| *q != p).map(|q| format!(" {} {}", st.names[q], old[q].get(k as usize))).collect::<String>())); }
                    _ => { let e = event(&g, &mv, NONE); m.make(p, mv); tell!(e); }
                }
            }
        }
        check(&m, &g, y);
    }
}

/// Moves the robber in the real game and says what the advised player would see of it.
fn steal(m: &mut Sim, p: usize, mv: Move, v: u8, h: usize, st: &Setup) -> String {
    let before = m.s.hand;
    m.make(p, mv);
    if v == NONE || before[v as usize].total() == 0 { return " steal nobody".into(); }
    let v = v as usize;
    let k = (0..5).find(|i| m.s.hand[v].get(*i) < before[v].get(*i)).unwrap();
    if p == h || v == h { format!(" steal {} {}", st.names[v], RES[k]) } else { format!(" steal {}", st.names[v]) }
}

/// The record must agree with the truth on everything visible, and its possible worlds must be real possibilities.
fn check(m: &Sim, g: &Game, y: &mut Tally) {
    let (a, b) = (&m.s, &g.sim.s);
    let h = g.hero();
    assert!(a.sett == b.sett && a.city == b.city && a.roads == b.roads && a.robber == b.robber, "pieces differ");
    assert!(a.knights == b.knights && a.road_own == b.road_own && a.army_own == b.army_own && a.deck_n == b.deck_n, "titles or deck differ");
    assert!(a.hand[h] == b.hand[h] && a.dev[h] == b.dev[h], "your own cards differ: {:?} {:?}", a.hand[h].arr(), b.hand[h].arr());
    for q in 0..g.np() {
        for w in &g.worlds { assert!(w.hand[q].total() == a.hand[q].total() && b.dev[q].total() == a.dev[q].total(), "hand sizes differ"); }
        if q != h && a.hand[q].total() > 0 { y.sure += g.worlds.iter().filter(|w| w.hand[q] == a.hand[q]).map(|w| w.w).sum::<f64>(); y.sure_n += 1; }
    }
    assert!(!g.warnings.iter().any(|w| w.contains("should not have")), "a legal event looked impossible: {:?}", g.warnings);
}
