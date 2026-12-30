//! Exact probabilities: dynamic programming over (hand, dice) and hypergeometric draws.
use crate::board::*;
use crate::game::State;
use crate::simd::Cards;

const CAP: usize = 9; // counts 0..=8
/// P(cost affordable, bank and port trades included) after 1..=rolls dice rolls.
pub fn afford(t: &Topo, b: &Board, s: &State, p: usize, cost: &[u8; 5], ratio: Cards, rolls: usize) -> Vec<f64> {
    let mut gain = [[0usize; 5]; 13];
    for r in 2..13 { for &h in &b.by_roll[r] { if h == NONE || h == s.robber { continue; } for &n in &t.hex_nodes[h as usize] { gain[r][b.res[h as usize] as usize] += (s.sett[p] >> n & 1) as usize + 2 * (s.city[p] >> n & 1) as usize; } } }
    // merge rolls that give the same cards
    let mut ev: Vec<([usize; 5], f64)> = vec![];
    for r in 2..13usize { let pr = (6 - (7i32 - r as i32).abs()) as f64 / 36.0; if let Some(e) = ev.iter_mut().find(|e| e.0 == gain[r]) { e.1 += pr } else { ev.push((gain[r], pr)) } }
    let size = CAP.pow(5);
    let dec = |mut i: usize| { let mut c = [0usize; 5]; for k in 0..5 { c[k] = i % CAP; i /= CAP; } c };
    let enc = |c: &[usize; 5]| c.iter().rev().fold(0, |a, x| a * CAP + (*x).min(CAP - 1));
    let ok: Vec<bool> = (0..size).map(|i| { let c = dec(i); let (mut miss, mut conv) = (0, 0); for k in 0..5 { let n = cost[k] as usize; if c[k] < n { miss += n - c[k] } else { conv += (c[k] - n) / ratio.get(k) as usize } } conv >= miss }).collect();
    let mut cur = vec![0f64; size];
    let mut st = [0usize; 5]; for k in 0..5 { st[k] = s.hand[p].get(k) as usize; }
    cur[enc(&st)] = 1.0;
    let mut out = vec![];
    for _ in 0..rolls {
        let mut nx = vec![0f64; size];
        for i in 0..size { if cur[i] == 0.0 { continue; } let c = dec(i); for (g, pr) in &ev { let mut d = c; for k in 0..5 { d[k] += g[k]; } nx[enc(&d)] += cur[i] * pr; } }
        cur = nx;
        out.push((0..size).filter(|i| ok[*i]).map(|i| cur[i]).sum());
    }
    out
}
fn choose(n: u32, k: u32) -> f64 { if k > n { return 0.0; } (0..k).map(|i| (n - i) as f64 / (i + 1) as f64).product() }
/// P(at least `need` of the `good` cards among `k` drawn from `n`).
pub fn hyper(n: u32, good: u32, k: u32, need: u32) -> f64 { (need..=k).map(|x| choose(good, x) * choose(n - good, k - x)).sum::<f64>() / choose(n, k) }
