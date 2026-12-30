mod advise; mod board; mod game; mod live; mod rng; mod mind; mod odds; mod rehearse; mod simd;
use board::*; use game::*; use mind::*; use rng::Rng; use simd::Cards;
use rayon::prelude::*;
use std::fmt::Write as _;
use std::time::Instant;

#[derive(Clone)]
pub struct Setup { played: [u8; 5], b: Board, s: State, rules: Rules, names: Vec<String>, hero: usize, first: usize, rolled: bool, unknown: [u8; 4], unknown_dev: [u8; 4], empty: bool }

/// Who sits across the table.
#[derive(Clone, Copy, PartialEq)]
enum Crowd { /// attentive players without quirks, using `Cfg::style`
    Sharp, /// different people every game
    Mixed, /// people of one kind
    Only(usize) }
#[derive(Clone)]
struct Cfg { plan: Vec<Goal>, style: [Style; 4], rules: Rules, force: Vec<u8>, crowd: Crowd }

const TR: usize = 26;
#[derive(Clone)]
struct Acc { n: u64, win: [u64; 4], none: u64, len: [u64; 80], traj: Box<[[u64; 4]; TR]>, road: [[u64; TR]; 4], army: [[u64; TR]; 4], step: [[u64; TR]; 12], src: [[u64; 6]; 4], gained: [[u64; 5]; 4], routes: Vec<(u32, u64)>, trades: u64, vp: [u64; 4] }
impl Acc {
    fn new() -> Acc { Acc { n: 0, win: [0; 4], none: 0, len: [0; 80], traj: Box::new([[0; 4]; TR]), road: [[0; TR]; 4], army: [[0; TR]; 4], step: [[0; TR]; 12], src: [[0; 6]; 4], gained: [[0; 5]; 4], routes: vec![], trades: 0, vp: [0; 4] } }
    fn route(&mut self, k: u32, c: u64) { if let Some(r) = self.routes.iter_mut().find(|r| r.0 == k) { r.1 += c } else { self.routes.push((k, c)) } }
    fn add(mut self, o: Acc) -> Acc {
        self.n += o.n; self.none += o.none; self.trades += o.trades;
        for i in 0..80 { self.len[i] += o.len[i]; }
        for p in 0..4 { self.win[p] += o.win[p]; self.vp[p] += o.vp[p]; for i in 0..6 { self.src[p][i] += o.src[p][i]; } for i in 0..5 { self.gained[p][i] += o.gained[p][i]; } for r in 0..TR { self.road[p][r] += o.road[p][r]; self.army[p][r] += o.army[p][r]; self.traj[r][p] += o.traj[r][p]; } }
        for k in 0..12 { for r in 0..TR { self.step[k][r] += o.step[k][r]; } }
        for (k, c) in o.routes { self.route(k, c); }
        self
    }
    fn p(&self, i: usize) -> f64 { self.win[i] as f64 / self.n as f64 }
    fn se(&self, i: usize) -> f64 { let p = self.p(i); (p * (1.0 - p) / self.n as f64).sqrt() }
    fn median_len(&self) -> usize { let mut c = 0; for i in 0..80 { c += self.len[i]; if c * 2 >= self.n { return i; } } 79 }
}

fn deal_unknown(st: &Setup, s: &mut State, sim_rate: &[[f32; 5]; 4], rng: &mut Rng) {
    for p in 0..s.np as usize {
        for _ in 0..st.unknown[p] {
            let r = &sim_rate[p]; let t: f32 = r.iter().sum(); let mut x = rng.f() * t;
            for i in 0..5 { if (x < r[i] || i == 4) && s.bank.get(i) > 0 { s.hand[p].add(i, 1); s.bank.sub(i, 1); break; } x -= r[i]; }
        }
    }
}

const CHUNK: u64 = 64;
fn sc(n: u64, scale: f64) -> u64 { ((n as f64 * scale) as u64 / CHUNK).max(4) * CHUNK }
fn run(t: &Topo, st: &Setup, c: &Cfg, n: u64, seed: u64, detail: bool) -> Acc {
    let chunks = (n + CHUNK - 1) / CHUNK;
    // one warmed-up template; every game starts as a plain copy of it
    let base = Sim::new(t, &st.b, c.rules, c.style, st.s, 0, st.hero, &c.plan);
    let rates = [base.rate(0), base.rate(1), base.rate(2), base.rate(3)];
    (0..chunks).into_par_iter().fold(Acc::new, |mut a, ch| {
        for j in 0..CHUNK { play(st, c, &base, &rates, None, seed.wrapping_add(ch * CHUNK + j), detail, &mut a, false); }
        a
    }).reduce(Acc::new, Acc::add)
}

/// Plays all options in growing batches on the same dice and drops an option once it is clearly behind the
/// `keep`-th best (4 standard errors). Survivors get the full `n` games, losers a fraction.
fn race(t: &Topo, h: usize, n: u64, seed: u64, keep: usize, count: usize, go: &(dyn Fn(usize, u64, u64) -> Acc + Sync)) -> Vec<Acc> {
    let _ = t;
    let mut acc: Vec<Acc> = (0..count).map(|_| Acc::new()).collect();
    let mut live: Vec<usize> = (0..count).collect();
    let mut done = 0;
    let mut size = (n / 16 / CHUNK).max(1) * CHUNK;
    while done < n && !live.is_empty() {
        let k = size.min(n - done);
        let new: Vec<Acc> = live.par_iter().map(|i| go(*i, k, seed + done)).collect();
        for (i, a) in live.iter().zip(new) { let old = std::mem::replace(&mut acc[*i], Acc::new()); acc[*i] = old.add(a); }
        done += k;
        size = done;
        if live.len() > keep {
            let mut r: Vec<(f64, f64)> = live.iter().map(|i| { let a = &acc[*i]; (a.p(h), ((a.win[h] + 1) as f64).sqrt() / a.n as f64) }).collect();
            r.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            let bar = r[keep - 1];
            live.retain(|i| { let a = &acc[*i]; let se = ((a.win[h] + 1) as f64).sqrt() / a.n as f64; a.p(h) + 4.0 * (se * se + bar.1 * bar.1).sqrt() >= bar.0 });
        }
    }
    acc
}

#[inline(always)]
fn play(st: &Setup, c: &Cfg, base: &Sim, rates: &[[f32; 5]; 4], dealt: Option<&State>, g: u64, detail: bool, a: &mut Acc, check: bool) -> i32 {
    let mut m = *base;
    m.seed(g);
    m.track = detail;
    let mut r = Rng::new(g, 3);
    if let Some(s) = dealt { m.s.hand = s.hand; m.s.bank = s.bank; } else { deal_unknown(st, &mut m.s, rates, &mut r); }
    let np = m.s.np as usize;
    // unplayed development cards the opponents already hold
    for q in 0..np { for _ in 0..st.unknown_dev[q] { if m.s.deck_n > 0 { let k = r.below(m.s.deck_n as u32) as usize; m.s.deck_n -= 1; m.s.deck.swap(k, m.s.deck_n as usize); let c = m.s.deck[m.s.deck_n as usize] as usize; m.s.dev[q].add(c, 1); } } }
    if c.crowd != Crowd::Sharp {
        let mut z = Rng::new(g, 6);
        for q in 0..np { let x = z.below(POOL as u32) as usize; if q != st.hero { m.sit(q, &people()[match c.crowd { Crowd::Only(k) => 64 * k + x % 64, _ => x }]); } }
    }
    m.first_look(|o, q| o == st.hero && st.unknown[q] == 0);
    let mut p = st.first;
    if st.empty { p = r.below(np as u32) as usize; m.draft(p, &c.force); }
    let mut w = -1i32;
    let start = p;
    let mut rolled = st.rolled;
    let (mut ro, mut ar) = (m.s.road_own, m.s.army_own);
    let (mut rs, mut as_) = ([false; 4], [false; 4]);
    'game: for round in 0..79u8 {
        m.round = round;
        if detail && (round as usize) < TR { for q in 0..np { a.traj[round as usize][q] += m.vp(q) as u64; } }
        loop {
            if check { m.blind(p, &mut r); }
            let win = m.turn(p, rolled);
            rolled = false;
            if check { m.check(); }
            if detail && (round as usize) < TR {
                if m.s.road_own != ro { ro = m.s.road_own; if ro != NONE && !rs[ro as usize] { rs[ro as usize] = true; a.road[ro as usize][round as usize] += 1; } }
                if m.s.army_own != ar { ar = m.s.army_own; if ar != NONE && !as_[ar as usize] { as_[ar as usize] = true; a.army[ar as usize][round as usize] += 1; } }
            }
            if win { w = p as i32; a.len[round as usize] += 1; break 'game; }
            p = (p + 1) % np;
            if p == start { break; }
        }
    }
    a.n += 1;
    for q in 0..np { a.vp[q] += m.vp(q) as u64; }
    if w >= 0 { a.win[w as usize] += 1 } else { a.none += 1; a.len[79] += 1; }
    if detail {
        let last = m.round as usize;
        for r in last + 1..TR { for q in 0..np { a.traj[r][q] += m.vp(q) as u64; } }
        for k in 0..c.plan.len().min(12) { if m.plan_done[k] != NONE && (m.plan_done[k] as usize) < TR { a.step[k][m.plan_done[k] as usize] += 1; } }
        for q in 0..np { for i in 0..5 { a.gained[q][i] += m.gained[q][i] as u64; } }
        a.trades += m.trades as u64;
        if w >= 0 {
            let q = w as usize; let s = &m.s;
            let v = [s.sett[q].count_ones(), s.city[q].count_ones(), (s.road_own == q as u8) as u32, (s.army_own == q as u8) as u32, s.dev[q].get(VPC) as u32];
            for i in 0..5 { a.src[q][i] += v[i] as u64; }
            if q == st.hero { a.route(v[0] | v[1] << 4 | v[2] << 8 | v[3] << 12 | v[4] << 16, 1); }
        }
    }
    w
}

// ---------------------------------------------------------------- input
fn place(x: &str, names: &[&str; 6], what: &str) -> Result<(usize, usize), String> {
    let bad = || format!("'{x}' is not a {what}: write hex:{what}, for example 7:{}. Options: {}", names[1], names.join(" "));
    let (h, c) = x.split_once(':').ok_or_else(bad)?;
    let h: usize = h.parse().map_err(|_| bad())?;
    if h >= NH { return Err(format!("hexes are numbered 0 to 18, not {h}")); }
    Ok((h, names.iter().position(|k| *k == c).ok_or_else(bad)?))
}
pub fn corner_of(t: &Topo, x: &str) -> Result<usize, String> { place(x, &CORNERS, "corner").map(|(h, c)| t.hex_nodes[h][c] as usize) }
pub fn side_of(t: &Topo, x: &str) -> Result<usize, String> { place(x, &SIDES, "side").map(|(h, c)| t.hex_edges[h][c] as usize) }
/// Stop with a plain message instead of a crash report.
fn quit(e: String) -> ! { eprintln!("error: {e}"); std::process::exit(2) }
fn corner(t: &Topo, x: &str) -> usize { corner_of(t, x).unwrap_or_else(|e| quit(e)) }
fn side(t: &Topo, x: &str) -> usize { side_of(t, x).unwrap_or_else(|e| quit(e)) }

fn blank(t: &Topo, np: usize) -> State {
    State { np: np as u8, sett: [0; 4], city: [0; 4], roads: [0; 4], all_roads: 0, occ: 0, blocked: !t.valid, hand: [Cards(0); 4], bank: Cards::new([19; 5]), dev: [Cards(0); 4], fresh: Cards(0), deck: [0; 25], deck_n: 0,
        knights: [0; 4], road_len: [0; 4], road_own: NONE, army_own: NONE, robber: 0, want: [Cards(0); 4], dev_used: false }
}

fn parse(t: &Topo, txt: &str) -> Setup {
    let mut b = Board::empty();
    let mut names: Vec<String> = vec![];
    let mut rules = Rules { distance: true, accept: 0.5, vp_to_win: 10 };
    let (mut hero, mut first, mut rolled) = (String::new(), String::new(), false);
    let (mut se, mut ci, mut ro): (Vec<(usize, usize)>, Vec<(usize, usize)>, Vec<(usize, usize)>) = (vec![], vec![], vec![]);
    let mut hand = [[0u8; 5]; 4]; let mut unknown = [0u8; 4]; let mut knights = [0u8; 4]; let mut dev = [[0u8; 5]; 4]; let mut unknown_dev = [0u8; 4];
    let mut robber = NONE; let mut road_own = NONE; let mut played = [0u8; 5];
    // lines may come in any order, but names have to be known first
    let (names_first, rest): (Vec<&str>, Vec<&str>) = txt.lines().partition(|l| l.trim_start().starts_with("players"));
    for line in names_first.into_iter().chain(rest) {
        let line = line.split('#').next().unwrap().trim(); if line.is_empty() { continue; }
        let w: Vec<&str> = line.split_whitespace().collect();
        let who = |n: &Vec<String>| n.iter().position(|x| x == w[1]).unwrap_or_else(|| quit(format!("unknown player {} in: {line}", w[1])));
        match w[0] {
            "players" => names = w[1..].iter().map(|x| x.to_string()).collect(),
            "hero" => hero = w[1].into(),
            "turn" => { first = w[1].into(); rolled = w.get(2) == Some(&"rolled"); }
            "hexes" => { assert_eq!(w.len(), 20, "need 19 hexes"); for (h, x) in w[1..].iter().enumerate() { b.res[h] = "LBSWOD".find(&x[..1]).expect("hex letter") as u8; if b.res[h] < 5 { b.num[h] = x[1..].parse().unwrap(); } } }
            "port" => { let e = side(t, w[1]); let k = if w[2] == "3:1" { 6 } else { RES.iter().position(|r| *r == w[2]).expect("port resource") as u8 + 1 }; for n in t.edge_nodes[e] { b.port[n as usize] = k; } }
            "settle" => { let p = who(&names); for x in &w[2..] { se.push((p, corner(t, x))); } }
            "city" => { let p = who(&names); for x in &w[2..] { ci.push((p, corner(t, x))); } }
            "road" => { let p = who(&names); for x in &w[2..] { ro.push((p, side(t, x))); } }
            "hand" => { let p = who(&names); if let Some(k) = w[2].strip_prefix('?') { unknown[p] = k.parse().unwrap(); } else { for c in w[2..].chunks(2) { hand[p][RES.iter().position(|r| *r == c[0]).unwrap()] = c[1].parse().unwrap(); } } }
            "knights" => knights[who(&names)] = w[2].parse().unwrap(),
            "dev" => { let p = who(&names); if let Some(k) = w[2].strip_prefix('?') { unknown_dev[p] = k.parse().unwrap(); } else { for c in w[2..].chunks(2) { dev[p][["knight", "vp", "roads", "plenty", "monopoly"].iter().position(|r| *r == c[0]).unwrap()] = c[1].parse().unwrap(); } } }
            "played" => for c in w[1..].chunks(2) { played[["knight", "vp", "roads", "plenty", "monopoly"].iter().position(|r| *r == c[0]).unwrap_or_else(|| quit(format!("unknown card in: {line}")))] = c[1].parse().unwrap(); },
            "longest" => road_own = who(&names) as u8,
            "robber" => robber = w[1].parse().unwrap(),
            "distance" => rules.distance = w[1] == "on",
            "accept" => rules.accept = w[1].parse().unwrap(),
            "win" => rules.vp_to_win = w[1].parse().unwrap(),
            k => quit(format!("unknown line in the position: {k}")),
        }
    }
    b.finish(t);
    let mut s = blank(t, names.len());
    s.robber = if robber == NONE { b.res.iter().position(|r| *r == 5).unwrap_or(0) as u8 } else { robber };
    for p in 0..4 { s.hand[p] = Cards::new(hand[p]); s.dev[p] = Cards::new(dev[p]); } s.knights = knights;
    for i in 0..5 { s.bank.sub(i, (0..names.len()).map(|p| hand[p][i]).sum::<u8>()); }
    let mut left = DEV_FULL;
    for c in 1..5 { left[c] -= played[c]; }
    for p in 0..names.len() { left[KNIGHT] -= knights[p]; for c in 0..5 { left[c] -= dev[p][c]; } }
    for c in 0..5 { for _ in 0..left[c] { s.deck[s.deck_n as usize] = c as u8; s.deck_n += 1; } }
    if let Some(p) = (0..names.len()).find(|p| knights[*p] >= 3) { let m = (0..names.len()).max_by_key(|q| knights[*q]).unwrap_or(p); s.army_own = m as u8; }
    let mut m = Sim::new(t, &b, rules, [Style::DEFAULT; 4], s, 0, 9, &[]);
    for &(p, n) in &se { assert!(m.s.occ >> n & 1 == 0, "two buildings on one corner"); m.put_settle_d(p, n); }
    for &(p, n) in &ci { m.put_settle_d(p, n); m.upgrade(p, n); }
    for &(p, e) in &ro { assert!(m.s.all_roads >> e & 1 == 0, "two roads on one side"); m.put_road_d(p, e); }
    if road_own != NONE { m.s.road_own = road_own; }
    let s = m.s;
    let id = |x: &str| names.iter().position(|n| n == x).unwrap_or(0);
    Setup { played, empty: se.is_empty() && ci.is_empty(), hero: id(&hero), first: id(&first), rolled, unknown, unknown_dev, s, rules, b, names }
}

fn random_board(t: &Topo, r: &mut Rng) -> Board {
    let mut b = Board::empty();
    let mut tiles = vec![0u8, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5];
    let mut nums = vec![2u8, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12];
    let mut ports = vec![1u8, 2, 3, 4, 5, 6, 6, 6, 6];
    let mut sh = |v: &mut Vec<u8>| for i in (1..v.len()).rev() { let k = r.below(i as u32 + 1) as usize; v.swap(i, k); };
    sh(&mut tiles); sh(&mut nums); sh(&mut ports);
    let mut k = 0;
    for h in 0..NH { b.res[h] = tiles[h]; if tiles[h] < 5 { b.num[h] = nums[k]; k += 1; } }
    for (i, s) in ["7:N", "12:NE", "17:NE", "18:SE", "15:S", "6:S", "1:SW", "0:NW", "3:N"].iter().enumerate() { for n in t.edge_nodes[side(t, s)] { b.port[n as usize] = ports[i]; } }
    b.finish(t);
    b
}
pub fn random_setup(t: &Topo, seed: u64, np: usize) -> Setup {
    let mut r = Rng::new(seed, 9);
    let b = random_board(t, &mut r);
    let mut s = blank(t, np);
    for c in 0..5 { for _ in 0..DEV_FULL[c] { s.deck[s.deck_n as usize] = c as u8; s.deck_n += 1; } }
    s.robber = b.res.iter().position(|x| *x == 5).unwrap() as u8;
    Setup { played: [0; 5], b, s, rules: Rules { distance: true, accept: 0.5, vp_to_win: 10 }, names: (0..np).map(|p| format!("p{p}")).collect(), hero: 0, first: 0, rolled: false, unknown: [0; 4], unknown_dev: [0; 4], empty: true }
}

// ---------------------------------------------------------------- strategy search
fn goal_name(t: &Topo, b: &Board, g: &Goal) -> String {
    match g { Goal::Settle(n) => format!("settle [{}]", b.node_name(t, *n as usize)), Goal::City(n) => format!("city [{}]", b.node_name(t, *n as usize)), Goal::Road => "longest road".into(), Goal::Army => "largest army".into(), Goal::Dev => "1 dev card".into() }
}
pub fn plan_name(t: &Topo, b: &Board, p: &[Goal]) -> String { if p.is_empty() { "free play".into() } else { p.iter().map(|g| goal_name(t, b, g)).collect::<Vec<_>>().join(" > ") } }

pub fn reachable(t: &Topo, s: &State, p: usize, rules: Rules, max: u8) -> Vec<(u8, u8)> {
    let mine = s.sett[p] | s.city[p];
    let mut blocked = s.occ | !t.valid;
    if rules.distance { for n in 0..NN { if s.occ >> n & 1 == 1 { blocked |= t.nbr[n]; } } }
    let mut d = [NONE; NN];
    let mut q = vec![];
    for n in 0..NN { if mine >> n & 1 == 1 || (s.roads[p] & t.edge_nbr[n] != 0 && s.occ >> n & 1 == 0) { d[n] = 0; q.push(n); } }
    let mut i = 0;
    while i < q.len() { let n = q[i]; i += 1; if d[n] >= max || (s.occ & !mine) >> n & 1 == 1 { continue; } for k in 0..t.node_deg[n] as usize { let (m, e) = (t.node_adj[n][k] as usize, t.node_edge[n][k]); if d[m] == NONE && s.all_roads >> e & 1 == 0 { d[m] = d[n] + 1; q.push(m); } } }
    (0..NN).filter(|n| d[*n] != NONE && blocked >> n & 1 == 0).map(|n| (n as u8, d[n])).collect()
}

fn search(t: &Topo, st: &Setup, base: &Cfg, scale: f64, depth: usize, log: bool) -> Vec<(Vec<Goal>, f64, u64)> {
    let h = st.hero;
    let spots = reachable(t, &st.s, st.hero, base.rules, 3);
    let own: Vec<u8> = (0..NN as u8).filter(|n| st.s.sett[h] >> n & 1 == 1).collect();
    let mut beam: Vec<Vec<Goal>> = vec![vec![]];
    let mut all: Vec<(Vec<Goal>, f64, u64)> = vec![];
    let mut seed = 1u64 << 40;
    let mut last = 0.0;
    for lvl in 0..depth {
        let mut cand: Vec<Vec<Goal>> = vec![];
        for pre in &beam {
            let mut g: Vec<Goal> = vec![Goal::Army, Goal::Dev, Goal::Road];
            g.extend(spots.iter().map(|x| Goal::Settle(x.0)));
            g.extend(own.iter().map(|n| Goal::City(*n)));
            for x in pre { if let Goal::Settle(n) = x { g.push(Goal::City(*n)); } }
            for x in g {
                if x != Goal::Dev && pre.contains(&x) { continue; }
                let mut p = pre.clone(); p.push(x);
                if !cand.contains(&p) { cand.push(p); }
            }
        }
        let mut keep = cand;
        let mut res: Vec<(Vec<Goal>, f64, u64)> = vec![];
        // Successive halving. The first cut also looks at average points, because wins alone are noisy when they are rare.
        for (stage, (n, k)) in [(sc(2000, scale), 24usize), (sc(12000, scale), 8), (sc(60000, scale), 4)].into_iter().enumerate() {
            seed += 1 << 32;
            res = keep.par_iter().map(|p| { let a = run(t, st, &Cfg { plan: p.clone(), ..base.clone() }, n, seed, false); (p.clone(), a.p(h) + if stage == 0 { 0.01 * a.vp[h] as f64 / a.n as f64 } else { 0.0 }, a.n) }).collect();
            res.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            if stage > 0 { all.extend(res.iter().cloned()); }
            res.truncate(k);
            keep = res.iter().map(|r| r.0.clone()).collect();
        }
        if log { eprintln!("  depth {}: best {:.2}%  {}", lvl + 1, 100.0 * res[0].1, plan_name(t, &st.b, &res[0].0)); }
        beam = keep;
        if lvl >= 2 && res[0].1 < last + 0.0008 { break; }
        last = res[0].1.max(last);
    }
    // most-sampled estimate of each plan
    all.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.partial_cmp(&a.1).unwrap()));
    let mut out: Vec<(Vec<Goal>, f64, u64)> = vec![];
    for r in all { if !out.iter().any(|o| o.0 == r.0) { out.push(r); } }
    out.sort_by(|a, b| (b.2 >= sc(60000, scale)).cmp(&(a.2 >= sc(60000, scale))).then(b.1.partial_cmp(&a.1).unwrap()));
    out
}

fn esc(s: &str) -> String { s.replace('\\', "\\\\").replace('"', "\\\"") }

fn analyze(t: &Topo, st: &Setup, scale: f64, json: Option<&str>) {
    let t0 = Instant::now();
    let np = st.s.np as usize; let h = st.hero; let b = &st.b;
    let base = Cfg { plan: vec![], style: [Style::DEFAULT; 4], rules: st.rules, force: vec![], crowd: Crowd::Mixed };
    let mut o = String::new(); let mut j = String::from("{");
    let mut games = 0u64;
    macro_rules! out { ($($x:tt)*) => { { let _ = writeln!(o, $($x)*); } } }
    if st.empty { opening(t, st, scale); return; }
    // 1. position
    out!("== POSITION ==");
    let m = Sim::new(t, b, st.rules, base.style, st.s, 0, h, &[]);
    let _ = write!(j, "\"players\":[");
    for p in 0..np {
        let mut pr = [0f32; 5]; for n in 0..NN { let k = (st.s.sett[p] >> n & 1) as f32 + 2.0 * (st.s.city[p] >> n & 1) as f32; for i in 0..5 { pr[i] += k * b.node_prod[n][i] * 36.0; } }
        out!("{:8} {} VP, road {}, pips per 36 rolls: wood {:.0} brick {:.0} sheep {:.0} wheat {:.0} ore {:.0} = {:.0}{}", st.names[p], m.vis(p), st.s.road_len[p], pr[0], pr[1], pr[2], pr[3], pr[4], pr.iter().sum::<f32>(), if p == h { "   <- you" } else { "" });
        let _ = write!(j, "{}{{\"name\":\"{}\",\"vp\":{},\"road\":{},\"pips\":{:?}}}", if p > 0 { "," } else { "" }, esc(&st.names[p]), m.vis(p), st.s.road_len[p], pr);
    }
    let _ = write!(j, "],\"hero\":{h}");
    // 2. search
    eprintln!("searching plans...");
    let found = search(t, st, &base, scale, 7, true);
    // longer versions of a plan that never get to their extra goals play identically: keep the shortest
    let mut finals: Vec<Vec<Goal>> = vec![];
    for f in &found {
        if finals.len() == 5 { break; }
        let same = |a: &Vec<Goal>, b: &Vec<Goal>| a.iter().zip(b).all(|(x, y)| x == y);
        if let Some(q) = finals.iter_mut().find(|q| same(q, &f.0)) { if f.0.len() < q.len() && f.1 >= found[0].1 - 0.0005 { *q = f.0.clone(); } } else { finals.push(f.0.clone()); }
    }
    let spots = reachable(t, &st.s, st.hero, st.rules, 3);
    let best_spot = found.iter().find_map(|f| f.0.iter().find(|g| matches!(g, Goal::Settle(_))).copied());
    let mut named: Vec<(String, Vec<Goal>)> = vec![("free play (bot decides)".into(), vec![]), ("longest road first".into(), vec![Goal::Road]), ("largest army first".into(), vec![Goal::Army])];
    if let Some(s) = best_spot { named.push(("best spot, then longest road".into(), vec![s, Goal::Road])); named.push(("best spot, then largest army".into(), vec![s, Goal::Army])); if let Goal::Settle(n) = s { named.push(("best spot, city there, army".into(), vec![s, Goal::City(n), Goal::Army])); } }
    let vs = sc(150_000, scale); let seed = 7u64 << 50;
    let nf = finals.len();
    let mut all: Vec<(String, Vec<Goal>)> = finals.drain(..).map(|f| (plan_name(t, b, &f), f)).collect();
    all.extend(named.into_iter().map(|(n, p)| (format!("({n})"), p)));
    let accs = race(t, h, vs, seed, 2, all.len(), &|i, n, s| run(t, st, &Cfg { plan: all[i].1.clone(), ..base.clone() }, n, s, false));
    let mut rows: Vec<(String, Vec<Goal>, Acc)> = all.into_iter().zip(accs).map(|((n, p), a)| { games += a.n; (n, p, a) }).collect();
    rows[..nf].sort_by(|x, y| y.2.p(h).partial_cmp(&x.2.p(h)).unwrap());
    let best = rows[0].1.clone();
    out!("\n== PLANS, re-tested on up to {} fresh games each ==", vs);
    let _ = write!(j, ",\"plans\":[");
    for (i, (n, _, a)) in rows.iter().enumerate() {
        out!("{:5.2}% ±{:.2}  {}", 100.0 * a.p(h), 196.0 * a.se(h), n);
        let _ = write!(j, "{}{{\"plan\":\"{}\",\"win\":{:.5},\"se\":{:.5}}}", if i > 0 { "," } else { "" }, esc(n), a.p(h), a.se(h));
    }
    // 3. what to aim for right now
    let mut nx: Vec<(String, f64, f64)> = vec![];
    let mut first: Vec<Goal> = vec![Goal::Army, Goal::Road, Goal::Dev]; first.extend(spots.iter().map(|x| Goal::Settle(x.0))); first.extend((0..NN as u8).filter(|n| st.s.sett[h] >> n & 1 == 1).map(Goal::City));
    let accs = race(t, h, sc(40_000, scale), seed, 4, first.len(), &|i, n, s| run(t, st, &Cfg { plan: vec![first[i]], ..base.clone() }, n, s, false));
    for (g, a) in first.iter().zip(accs) { games += a.n; nx.push((goal_name(t, b, g), a.p(h), a.se(h))); }
    nx.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    out!("\n== FIRST TARGET (then free play) ==");
    let _ = write!(j, "],\"first\":[");
    for (i, (n, p, se)) in nx.iter().enumerate() { if i < 12 { out!("{:5.2}% ±{:.2}  {}", 100.0 * p, 196.0 * se, n); } let _ = write!(j, "{}{{\"goal\":\"{}\",\"win\":{p:.5},\"se\":{se:.5}}}", if i > 0 { "," } else { "" }, esc(n)); }
    // 4. best plan in detail
    let bc = Cfg { plan: best.clone(), ..base.clone() };
    let a = run(t, st, &bc, vs, seed + (1 << 44), true); games += a.n;
    let nn = a.n as f64;
    out!("\n== BEST PLAN IN DETAIL ==\n{}", plan_name(t, b, &best));
    out!("wins: {}   median length {} rounds", (0..np).map(|p| format!("{} {:.1}%", st.names[p], 100.0 * a.p(p))).collect::<Vec<_>>().join(", "), a.median_len() + 1);
    let _ = write!(j, "],\"best\":{{\"plan\":[{}],\"wins\":[{}],\"median_rounds\":{},\"steps\":[", best.iter().map(|g| format!("\"{}\"", esc(&goal_name(t, b, g)))).collect::<Vec<_>>().join(","), (0..np).map(|p| format!("{:.5}", a.p(p))).collect::<Vec<_>>().join(","), a.median_len() + 1);
    for (k, g) in best.iter().enumerate() {
        let tot: u64 = a.step[k].iter().sum(); let mut c = 0; let mut med = 0; for r in 0..TR { c += a.step[k][r]; if c * 2 >= tot.max(1) { med = r; break; } }
        out!("  step {}: {:55} finished (or became impossible) in {:3.0}% of games, median round {}", k + 1, goal_name(t, b, g), 100.0 * tot as f64 / nn, med + 1);
        let _ = write!(j, "{}{{\"reached\":{:.4},\"median_round\":{}}}", if k > 0 { "," } else { "" }, tot as f64 / nn, med + 1);
    }
    out!("average VP at the start of each round:");
    let _ = write!(j, "],\"traj\":[");
    for p in 0..np {
        out!("  {:8} {}", st.names[p], (0..18).map(|r| format!("{:4.1}", a.traj[r][p] as f64 / nn)).collect::<Vec<_>>().join(" "));
        let _ = write!(j, "{}[{}]", if p > 0 { "," } else { "" }, (0..TR).map(|r| format!("{:.2}", a.traj[r][p] as f64 / nn)).collect::<Vec<_>>().join(","));
    }
    let _ = write!(j, "],\"titles\":[");
    for p in 0..np {
        let f = |x: &[u64; TR], k: usize| 100.0 * x[..k].iter().sum::<u64>() as f64 / nn;
        out!("  {:8} ever holds longest road {:3.0}% (by round 3: {:.0}%), largest army {:3.0}%", st.names[p], f(&a.road[p], TR), f(&a.road[p], 3), f(&a.army[p], TR));
        let _ = write!(j, "{}{{\"road\":{:.3},\"road_by3\":{:.3},\"army\":{:.3}}}", if p > 0 { "," } else { "" }, f(&a.road[p], TR), f(&a.road[p], 3), f(&a.army[p], TR));
    }
    let mut rt = a.routes.clone(); rt.sort_by(|x, y| y.1.cmp(&x.1));
    out!("how your wins look:");
    let _ = write!(j, "],\"routes\":[");
    for (i, (k, c)) in rt.iter().take(6).enumerate() {
        let v = [k & 15, k >> 4 & 15, k >> 8 & 15, k >> 12 & 15, k >> 16 & 15];
        out!("  {:4.1}%  {} cities, {} settlements{}{}{}", 100.0 * *c as f64 / a.win[h].max(1) as f64, v[1], v[0], if v[2] == 1 { ", longest road" } else { "" }, if v[3] == 1 { ", largest army" } else { "" }, if v[4] > 0 { format!(", {} VP cards", v[4]) } else { String::new() });
        let _ = write!(j, "{}{{\"share\":{:.4},\"s\":{},\"c\":{},\"road\":{},\"army\":{},\"vpc\":{}}}", if i > 0 { "," } else { "" }, *c as f64 / a.win[h].max(1) as f64, v[0], v[1], v[2], v[3], v[4]);
    }
    let w = a.win[h].max(1) as f64;
    let sh = |k: usize| 100.0 * a.src[h][k] as f64 / w;
    out!("  in your wins: army held {:.0}%, longest road held {:.0}%, {:.1} cities, {:.1} VP cards on average", sh(3), sh(2), sh(1) / 100.0, sh(4) / 100.0);
    let _ = write!(j, "],\"win_army\":{:.1},\"win_road\":{:.1}}}", sh(3), sh(2));
    // 5. robber
    out!("\n== ROBBER, if you move it now (knight or 7) ==");
    let mut rb: Vec<(String, f64, f64)> = vec![];
    let ref_win = { let a = run(t, st, &bc, sc(40_000, scale), seed, false); games += a.n; a.p(h) };
    let mut opts: Vec<(usize, usize)> = vec![];
    for hx in 0..NH { for q in 0..np { if hx as u8 != st.s.robber && q != h && t.hex_nodes[hx].iter().any(|n| (st.s.sett[q] | st.s.city[q]) >> n & 1 == 1) { opts.push((hx, q)); } } }
    let accs = race(t, h, sc(40_000, scale), seed, 4, opts.len(), &|i, n, s| { let mut s2 = st.clone(); s2.s.robber = opts[i].0 as u8; run_steal(t, &s2, &bc, n, s, opts[i].1) });
    for (&(hx, q), a) in opts.iter().zip(accs) { games += a.n; rb.push((format!("{} and steal from {}", b.hex_name(hx), st.names[q]), a.p(h), a.se(h))); }
    rb.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let _ = write!(j, ",\"reference\":{ref_win:.5},\"robber\":[");
    for (i, (n, p, se)) in rb.iter().enumerate() { if i < 6 { out!("{:5.2}% ({:+.2})  {}", 100.0 * p, 100.0 * (p - ref_win), n); } let _ = write!(j, "{}{{\"move\":\"{}\",\"win\":{p:.5},\"se\":{se:.5}}}", if i > 0 { "," } else { "" }, esc(n)); }
    // 6. cards and trades
    out!("\n== WHAT ONE MORE CARD IS WORTH NOW ==");
    let _ = write!(j, "],\"card\":[");
    let mut cv: Vec<(usize, f64)> = (0..5).map(|i| { let mut s2 = st.clone(); s2.s.hand[h].add(i, 1); s2.s.bank.sub(i, 1); let a = run(t, &s2, &bc, sc(40_000, scale), seed, false); games += a.n; (i, a.p(h) - ref_win) }).collect();
    for (i, v) in &cv { let _ = write!(j, "{}{v:.5}", if *i > 0 { "," } else { "" }); }
    cv.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    out!("{}", cv.iter().map(|(i, v)| format!("{} {:+.2}", RES[*i], 100.0 * v)).collect::<Vec<_>>().join("   "));
    out!("\n== 1:1 TRADES NOW (change in your win chance) ==");
    let mut tr: Vec<(String, f64)> = vec![];
    let mut opts: Vec<(usize, usize, usize)> = vec![];
    for g in 0..5 { for k in 0..5 { for q in 0..np { if st.s.hand[h].get(g) > 0 && k != g && q != h && (st.unknown[q] > 0 || st.s.hand[q].get(k) > 0) { opts.push((g, k, q)); } } } }
    let accs = race(t, h, sc(40_000, scale), seed, 4, opts.len(), &|i, n, s| {
        let (g, k, q) = opts[i];
        let mut s2 = st.clone();
        s2.s.hand[h].sub(g, 1); s2.s.hand[h].add(k, 1); s2.s.hand[q].add(g, 1);
        if s2.unknown[q] > 0 { s2.s.bank.sub(k, 1); s2.unknown[q] -= 1; } else { s2.s.hand[q].sub(k, 1); }
        run(t, &s2, &bc, n, s, false)
    });
    for (&(g, k, q), a) in opts.iter().zip(accs) { games += a.n; tr.push((format!("give {} get {} with {}", RES[g], RES[k], st.names[q]), a.p(h) - ref_win)); }
    tr.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let _ = write!(j, "],\"trades\":[");
    for (i, (n, v)) in tr.iter().enumerate() { if i < 6 || i + 2 >= tr.len() { out!("{:+.2}  {}", 100.0 * v, n); } let _ = write!(j, "{}{{\"trade\":\"{}\",\"delta\":{v:.5}}}", if i > 0 { "," } else { "" }, esc(n)); }
    // 7. exact odds
    out!("\n== EXACT ODDS (dynamic programming, no player trades, robber stays put) ==");
    let _ = write!(j, "],\"odds\":[");
    for (i, (n, c)) in [("road", ROAD), ("settlement", SETTLE), ("dev card", DEV), ("city", CITY)].iter().enumerate() {
        let v = odds::afford(t, b, &st.s, h, c, Cards::new(m.ratio(h)), np * 5 + 1);
        out!("{:10} affordable after your next rolls: {}", n, (0..6).map(|k| format!("turn {} {:3.0}%", k + 1, 100.0 * v[k * np])).collect::<Vec<_>>().join(", "));
        let _ = write!(j, "{}{{\"what\":\"{n}\",\"p\":[{}]}}", if i > 0 { "," } else { "" }, (0..6).map(|k| format!("{:.4}", v[k * np])).collect::<Vec<_>>().join(","));
    }
    let kn = st.s.deck[..st.s.deck_n as usize].iter().filter(|c| **c == 0).count() as u32;
    let need = 3u32.saturating_sub(st.s.knights[h] as u32 + st.s.dev[h].get(0) as u32);
    let hy: Vec<f64> = (1..=6).map(|k| odds::hyper(st.s.deck_n as u32, kn, k, need)).collect();
    out!("chance that k cards bring the {} knights you still need: {}", need, hy.iter().enumerate().map(|(k, p)| format!("{}: {:.0}%", k + 1, 100.0 * p.abs())).collect::<Vec<_>>().join(", "));
    let _ = write!(j, "],\"knights\":[{}]", hy.iter().map(|p| format!("{p:.4}")).collect::<Vec<_>>().join(","));
    // 8. robustness
    out!("\n== WHAT-IFS: does the plan survive? (best plan | longest-road plan | army-first plan) ==");
    let road = Cfg { plan: best_spot.into_iter().chain([Goal::Road]).collect(), ..base.clone() };
    let army = Cfg { plan: best_spot.into_iter().chain([Goal::Army]).collect(), ..base.clone() };
    let _ = write!(j, ",\"whatif\":[");
    let mut first = true;
    let mut wi = |name: &str, s2: &Setup, f: &dyn Fn(&mut Cfg), o: &mut String, games: &mut u64| {
        let v: Vec<f64> = [&bc, &road, &army].iter().map(|c| { let mut c = (*c).clone(); c.rules = s2.rules; f(&mut c); let a = run(t, s2, &c, sc(40_000, scale), seed, false); *games += a.n; a.p(h) }).collect();
        let _ = writeln!(o, "{:5.1}% | {:5.1}% | {:5.1}%   {}", 100.0 * v[0], 100.0 * v[1], 100.0 * v[2], name);
        let _ = write!(j, "{}{{\"case\":\"{}\",\"best\":{:.5},\"road\":{:.5},\"army\":{:.5}}}", if first { "" } else { "," }, name, v[0], v[1], v[2]); first = false;
    };
    let id = |_: &mut Cfg| {};
    wi("as entered", st, &id, &mut o, &mut games);
    for ac in [0.0, 0.25, 0.8] { let mut s2 = st.clone(); s2.rules.accept = ac; wi(&format!("trade acceptance {ac}"), &s2, &id, &mut o, &mut games); }
    { let mut s2 = st.clone(); s2.rules.distance = !s2.rules.distance; s2.s.blocked = s2.s.occ | !t.valid; if s2.rules.distance { for n in 0..NN { if s2.s.occ >> n & 1 == 1 { s2.s.blocked |= t.nbr[n]; } } } wi(if s2.rules.distance { "distance rule on" } else { "adjacent settlements allowed (same plan)" }, &s2, &id, &mut o, &mut games); }
    { let mut s2 = st.clone(); if s2.s.knights[h] > 0 { s2.s.knights[h] -= 1; s2.s.dev[h].add(0, 1); wi("your knight is still in hand", &s2, &id, &mut o, &mut games); } }
    if np == 3 { let mut s2 = st.clone(); let (a, c) = ((h + 1) % 3, (h + 2) % 3); macro_rules! sw { ($($f:ident),*) => { $( s2.s.$f.swap(a, c); )* } } sw!(sett, city, roads, hand, dev, knights, road_len, want); s2.unknown.swap(a, c); s2.unknown_dev.swap(a, c); if s2.s.road_own == a as u8 { s2.s.road_own = c as u8 } else if s2.s.road_own == c as u8 { s2.s.road_own = a as u8 } if s2.s.army_own == a as u8 { s2.s.army_own = c as u8 } else if s2.s.army_own == c as u8 { s2.s.army_own = a as u8 } wi("opponents play in the other order", &s2, &id, &mut o, &mut games); }
    wi("attentive opponents without quirks", st, &|c: &mut Cfg| c.crowd = Crowd::Sharp, &mut o, &mut games);
    for (k, n) in KINDS.iter().enumerate() { wi(&format!("only {n}"), st, &|c: &mut Cfg| c.crowd = Crowd::Only(k), &mut o, &mut games); }
    let el = t0.elapsed().as_secs_f64();
    let _ = write!(j, "],\"seconds\":{el:.1}}}");
    print!("{o}");
    println!("\n{:.1}s total; {} games in the report on top of the plan search", el, games);
    if let Some(f) = json { std::fs::write(f, j).unwrap(); }
}

fn run_steal(t: &Topo, st: &Setup, c: &Cfg, n: u64, seed: u64, q: usize) -> Acc {
    // Deal hidden hands first, then steal, by folding the theft into the dealt cards of each game.
    let chunks = n / CHUNK;
    let base = Sim::new(t, &st.b, c.rules, c.style, st.s, 0, st.hero, &c.plan);
    let rates = [base.rate(0), base.rate(1), base.rate(2), base.rate(3)];
    (0..chunks).into_par_iter().fold(Acc::new, |mut a, ch| { for j in 0..CHUNK {
        let g = seed + ch * CHUNK + j;
        let mut s2 = base.s; let mut r = Rng::new(g, 5);
        deal_unknown(st, &mut s2, &rates, &mut r);
        let k = s2.hand[q].total();
        if k > 0 { let mut x = r.below(k) as u8; for i in 0..5 { let n = s2.hand[q].get(i); if x < n { s2.hand[q].sub(i, 1); s2.hand[st.hero].add(i, 1); break; } x -= n; } }
        play(st, c, &base, &rates, Some(&s2), g, false, &mut a, false);
    } a }).reduce(Acc::new, Acc::add)
}

fn opening(t: &Topo, st: &Setup, scale: f64) {
    println!("== EMPTY BOARD: first settlement ranking (random seat) ==");
    let base = Cfg { plan: vec![], style: [Style::DEFAULT; 4], rules: st.rules, force: vec![], crowd: Crowd::Mixed };
    let mut c: Vec<u8> = (0..NN as u8).collect(); c.sort_by_key(|n| -(st.b.node_pips[*n as usize] as i32)); c.truncate(20);
    let mut r: Vec<(u8, f64, f64)> = c.iter().map(|n| { let a = run(t, st, &Cfg { force: vec![*n], ..base.clone() }, sc(40_000, scale), 5, false); (*n, a.p(st.hero), a.se(st.hero)) }).collect();
    r.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (n, p, se) in r.iter().take(12) { println!("{:5.2}% ±{:.2}  {} pips  {}", 100.0 * p, 196.0 * se, st.b.node_pips[*n as usize], st.b.node_name(t, *n as usize)); }
}

fn tune(t: &Topo, iters: usize) {
    let sets: Vec<Setup> = (0..4000u64).map(|i| random_setup(t, i, 3 + (i % 2) as usize)).collect();
    let eval = |x: Style, r: Style, seed: u64| -> f64 { // excess win share of one x-player against r-players
        let v: f64 = (0..sets.len()).into_par_iter().map(|i| { let mut st = sets[i].clone(); let np = st.s.np as usize; let mut s = 0.0; for k in 0..4u64 { let hero = ((i as u64 + k) % np as u64) as usize; st.hero = hero; let mut sty = [r; 4]; sty[hero] = x; let c = Cfg { plan: vec![], style: sty, rules: st.rules, force: vec![], crowd: Crowd::Sharp }; let mut a = Acc::new(); let base = Sim::new(t, &st.b, c.rules, c.style, st.s, 0, hero, &[]); let w = play(&st, &c, &base, &[[0.0; 5]; 4], None, seed + i as u64 * 8 + k, false, &mut a, false); s += (w == hero as i32) as u8 as f64 * np as f64; } s }).sum();
        v / (sets.len() as f64 * 4.0)
    };
    let mut cur = Style::DEFAULT; let mut r = Rng::new(77, 0); let mut sig = 0.35f32;
    let g = |r: &mut Rng| { let mut s = 0.0; for _ in 0..12 { s += r.f(); } s - 6.0 };
    for it in 0..iters {
        let lam = 10; let mut pop: Vec<([f32; STYLE_LEN], f64)> = vec![];
        for _ in 0..lam { let mut a = cur.to_arr(); for v in a.iter_mut() { *v *= (sig * g(&mut r)).exp(); } let e = eval(Style::from_arr(a), cur, (it as u64) << 32); pop.push((a, e)); }
        pop.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let mut m = [0f32; STYLE_LEN]; for k in 0..3 { for i in 0..STYLE_LEN { m[i] += pop[k].0[i].ln() / 3.0; } } for v in m.iter_mut() { *v = v.exp(); }
        let c = Style::from_arr(m); let e = eval(c, cur, ((it as u64) << 32) + (1 << 28));
        if e > 1.004 { cur = c; } else { sig *= 0.85; }
        eprintln!("it {it} best {:.3} mean-of-3 {:.3} sigma {:.2} {}", pop[0].1, e, sig, if e > 1.004 { "accepted" } else { "" });
    }
    println!("{:?}\nvs default: {:.3} (1.0 = even)", cur, eval(cur, Style::DEFAULT, 9 << 40));
}

/// The whole board as JSON, for drawing: corners, sides and hexes with their codes and flat coordinates, and who is where.
fn pieces(t: &Topo, g: &live::Game) -> String {
    let xy = |p: (i32, i32)| format!("[{:.4},{:.4}]", p.0 as f64 * 0.5, p.1 as f64 * 0.8660254);
    let mut o = String::from("{\"hexes\":[");
    for h in 0..NH { let _ = write!(o, "{}{{\"id\":{h},\"name\":\"{}\",\"xy\":{}}}", if h > 0 { "," } else { "" }, g.st.b.hex_name(h), xy(t.hex_xy[h])); }
    o += "],\"corners\":[";
    let s = &g.sim.s;
    let mut c = "";
    for n in 0..NN { if t.valid >> n & 1 == 0 { continue; } let who = (0..g.np()).find(|p| (s.sett[*p] | s.city[*p]) >> n & 1 == 1); let _ = write!(o, "{c}{{\"code\":\"{}\",\"name\":\"{}\",\"xy\":{},\"who\":{},\"what\":{}}}", advise::corner_code(t, n), g.st.b.node_name(t, n), xy(t.node_xy[n]), who.map_or("null".into(), |p| format!("\"{}\"", g.name(p))), who.map_or("null", |p| if s.city[p] >> n & 1 == 1 { "\"city\"" } else { "\"settle\"" })); c = ","; }
    o += "],\"sides\":[";
    c = "";
    for e in 0..NE { if t.all_edges >> e & 1 == 0 { continue; } let [a, b] = t.edge_nodes[e]; let who = (0..g.np()).find(|p| s.roads[*p] >> e & 1 == 1); let _ = write!(o, "{c}{{\"code\":\"{}\",\"ends\":[{},{}],\"who\":{}}}", advise::side_code(t, e), xy(t.node_xy[a as usize]), xy(t.node_xy[b as usize]), who.map_or("null".into(), |p| format!("\"{}\"", g.name(p)))); c = ","; }
    let _ = write!(o, "],\"robber\":{},\"players\":[{}]}}\n", s.robber, g.st.names.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(","));
    o
}

fn main() {
    let t = Topo::new();
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    match a.get(1).map(|s| s.as_str()) {
        Some("analyze") => { let st = parse(&t, &std::fs::read_to_string(&a[2]).expect("board file")); analyze(&t, &st, if a.iter().any(|x| x == "--quick") { 0.2 } else { opt("--scale").map_or(1.0, |x| x.parse().unwrap()) }, opt("--json").as_deref()); }
        // following a real game: a file with the position, a line `log`, and what happened since
        Some(cmd @ ("show" | "do" | "undo" | "advise" | "answer" | "pieces")) => {
            let file = a.get(2).unwrap_or_else(|| quit(format!("catan {cmd} <game file>")));
            let txt = std::fs::read_to_string(file).unwrap_or_else(|e| quit(format!("{file}: {e}")));
            let (head, mut log) = live::split(&txt);
            let st = parse(&t, &head);
            let secs: f64 = opt("--secs").map_or(8.0, |x| x.parse().unwrap_or(8.0));
            let write = |log: &[String]| {
                // replace the file in one step, so a crash can never leave half a game
                let tmp = format!("{file}.tmp");
                std::fs::write(&tmp, format!("{}log\n{}{}", head, log.join("\n"), if log.is_empty() { "" } else { "\n" })).and_then(|_| std::fs::rename(&tmp, file)).unwrap_or_else(|e| quit(e.to_string()));
            };
            match cmd {
                "undo" => { let n = a.get(3).and_then(|x| x.parse().ok()).unwrap_or(1).min(log.len()); let gone = log.split_off(log.len() - n); let g = live::replay(&t, &st, &log).unwrap_or_else(|e| quit(e)); write(&log); println!("removed: {}\n{}", gone.join(" | "), advise::status(&g)); }
                "do" => {
                    let mut g = live::replay(&t, &st, &log).unwrap_or_else(|e| quit(e));
                    let events: Vec<String> = a[3..].iter().flat_map(|x| x.split(';')).map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
                    if events.is_empty() { quit("nothing to log: catan do game.txt \"roll 8\" \"end\"".into()); }
                    g.warnings.clear();
                    for e in &events { if let Err(x) = g.apply(e) { quit(format!("'{e}': {x}\nNothing was saved.")); } }
                    log.extend(events);
                    write(&log);
                    print!("{}", advise::status(&g));
                }
                _ => {
                    let g = live::replay(&t, &st, &log).unwrap_or_else(|e| quit(e));
                    match cmd {
                        "show" => print!("{}", advise::status(&g)),
                        "advise" => print!("{}", advise::advise(&g, secs, !a.iter().any(|x| x == "--short"))),
                        "answer" => { let w: Vec<&str> = a[3..].iter().take_while(|x| !x.starts_with("--")).flat_map(|x| x.split_whitespace()).collect(); print!("{}", advise::answer(&g, &w, secs * 0.5).unwrap_or_else(|e| quit(e))); }
                        _ => print!("{}", pieces(&t, &g)),
                    }
                }
            }
        }
        Some("rehearse") => {
            let games = opt("--games").map_or(200, |x| x.parse().unwrap());
            let np = opt("--players").map_or(3, |x| x.parse().unwrap());
            let think = opt("--secs").map_or(0.0, |x| x.parse().unwrap());
            let tm = Instant::now();
            let y = rehearse::rehearse(&t, games, np, think, opt("--seed").map_or(1, |x| x.parse().unwrap()));
            let p = y.wins as f64 / y.games as f64;
            println!("{} games, {np} players: seat won {:.1}% ±{:.1} (fair share {:.0}%), {} events and {:.0} rounds per game, {} questions per game, {:.0}s", y.games, 100.0 * p, 196.0 * (p * (1.0 - p) / y.games as f64).sqrt(), 100.0 / np as f64, y.events / y.games, y.rounds as f64 / y.games as f64, y.asked / y.games, tm.elapsed().as_secs_f64());
            println!("an opponent's exact hand was known with {:.0}% confidence on average", 100.0 * y.sure / y.sure_n.max(1) as f64);
            if a.iter().any(|x| x == "--log") { println!("{}", y.logs.join("\n")); }
        }
        Some("selftest") => {
            let n: u64 = opt("--games").map_or(20000, |x| x.parse().unwrap()); let tm = Instant::now();
            let a = (0..n).into_par_iter().fold(Acc::new, |mut a, i| { let mut st = random_setup(&t, i, 2 + (i % 3) as usize); st.rules.distance = i % 5 != 0; st.hero = 9; let c = Cfg { plan: vec![], style: [Style::DEFAULT; 4], rules: st.rules, force: vec![], crowd: Crowd::Mixed }; let base = Sim::new(&t, &st.b, c.rules, c.style, st.s, 0, 9, &[]); play(&st, &c, &base, &[[0.0; 5]; 4], None, i, true, &mut a, true); a }).reduce(Acc::new, Acc::add);
            let mut r = Rng::new(1, 1); let mut d = [0u64; 13]; for _ in 0..36_000_000 { d[r.dice()] += 1; }
            for k in 2..13 { let e = (6 - (7i32 - k as i32).abs()) as f64 * 1e6; assert!((d[k] as f64 - e).abs() < 6.0 * e.sqrt(), "dice {k}"); }
            let hash = a.win.iter().chain(&a.len).chain(&a.vp).chain(a.gained.iter().flatten()).chain(a.src.iter().flatten()).chain([&a.trades]).fold(0xcbf29ce484222325u64, |h, x| (h ^ x).wrapping_mul(0x100000001b3));
            println!("ok: {} random games checked after every turn, {} unfinished, median {} rounds, fingerprint {hash:016x}, {:.1}s", a.n, a.none, a.median_len() + 1, tm.elapsed().as_secs_f64());
        }
        Some("bench") => {
            // Best of several passes, one thread and all threads, plus a fingerprint of every game's outcome.
            let st = parse(&t, &std::fs::read_to_string(&a[2]).unwrap());
            let c = Cfg { plan: vec![], style: [Style::DEFAULT; 4], rules: st.rules, force: vec![], crowd: Crowd::Mixed };
            let n: u64 = opt("--games").map_or(100_000, |x| x.parse().unwrap());
            let reps = opt("--reps").map_or(5, |x| x.parse().unwrap());
            for th in [1, std::thread::available_parallelism().map_or(1, |x| x.get())] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(th).build().unwrap();
                let (mut best, mut hash) = (f64::MAX, 0u64);
                for _ in 0..reps {
                    let tm = Instant::now();
                    let r = pool.install(|| run(&t, &st, &c, n, 1, false));
                    best = best.min(tm.elapsed().as_secs_f64() / r.n as f64);
                    hash = r.win.iter().chain(&r.len).chain(&r.vp).fold(0xcbf29ce484222325, |h, x| (h ^ x).wrapping_mul(0x100000001b3));
                }
                println!("{th} thread(s): {:7.0} games/s, {:6.2} us per game, fingerprint {hash:016x}", 1.0 / best, best * 1e6 * th as f64);
            }
        }
        Some("tick") => {
            // Tiny benchmark for A/B runs: many short single-thread passes, print the fastest (ns per game) and a fingerprint.
            let st = parse(&t, &std::fs::read_to_string(&a[2]).unwrap());
            let c = Cfg { plan: vec![], style: [Style::DEFAULT; 4], rules: st.rules, force: vec![], crowd: Crowd::Mixed };
            let base = Sim::new(&t, &st.b, c.rules, c.style, st.s, 0, st.hero, &c.plan);
            let rates = [base.rate(0), base.rate(1), base.rate(2), base.rate(3)];
            let (mut best, mut hash) = (f64::MAX, 0);
            let games: u64 = opt("--games").map_or(1024, |x| x.parse().unwrap());
            for _ in 0..opt("--reps").map_or(12, |x| x.parse().unwrap()) {
                let mut r = Acc::new();
                let tm = Instant::now();
                for g in 0..games { play(&st, &c, &base, &rates, None, g, false, &mut r, false); }
                best = best.min(tm.elapsed().as_secs_f64() / games as f64);
                hash = r.win.iter().chain(&r.len).chain(&r.vp).fold(0xcbf29ce484222325u64, |h, x| (h ^ x).wrapping_mul(0x100000001b3));
            }
            println!("{:.1} {hash:016x}", best * 1e9);
        }
        Some("people") => {
            // How the personalities do against each other on random boards with random seats.
            let n: u64 = opt("--games").map_or(100_000, |x| x.parse().unwrap());
            let np = opt("--players").map_or(4, |x| x.parse().unwrap());
            let r = (0..n).into_par_iter().fold(|| ([[0u64; 2]; KINDS.len()], [0u64; 3], vec![0u64; 80]), |(mut k, mut s, mut l), g| {
                let mut st = random_setup(&t, g, np); st.hero = 9;
                let c = Cfg { plan: vec![], style: [Style::DEFAULT; 4], rules: st.rules, force: vec![], crowd: Crowd::Mixed };
                let base = Sim::new(&t, &st.b, c.rules, c.style, st.s, 0, 9, &[]);
                let mut a = Acc::new();
                let w = play(&st, &c, &base, &[[0.0; 5]; 4], None, g, true, &mut a, false);
                let mut z = Rng::new(g, 6);
                for q in 0..np { let x = z.below(POOL as u32) as usize / 64; k[x][0] += 1; k[x][1] += (w == q as i32) as u64; }
                s[0] += a.trades; s[1] += a.none; for i in 0..80 { l[i] += a.len[i]; }
                (k, s, l)
            }).reduce(|| ([[0u64; 2]; KINDS.len()], [0u64; 3], vec![0u64; 80]), |mut a, b| { for i in 0..KINDS.len() { for j in 0..2 { a.0[i][j] += b.0[i][j]; } } for i in 0..3 { a.1[i] += b.1[i]; } for i in 0..80 { a.2[i] += b.2[i]; } a });
            println!("{n} games, {np} players: {:.1} player trades per game, median length {} rounds, {} unfinished", r.1[0] as f64 / n as f64, { let mut c = 0; r.2.iter().position(|x| { c += x; c * 2 >= n }).unwrap() + 1 }, r.1[1]);
            for (i, k) in KINDS.iter().enumerate() { println!("{:18} win {:4.1}% of their games (fair share {:.0}%)", k, 100.0 * r.0[i][1] as f64 / r.0[i][0] as f64, 100.0 / np as f64); }
        }
        Some("copy") => {
            // What does starting a game from the shared template cost?
            let st = parse(&t, &std::fs::read_to_string(&a[2]).unwrap());
            let base = Sim::new(&t, &st.b, st.rules, [Style::DEFAULT; 4], st.s, 0, st.hero, &[]);
            let tm = Instant::now(); let mut x = 0u64;
            for g in 0..5_000_000u64 { let mut m = std::hint::black_box(base); m.seed(g); x ^= std::hint::black_box(&m).dice.0; }
            println!("Sim {} bytes, State {} bytes, copy + seed {:.0} ns ({x:x})", std::mem::size_of::<Sim>(), std::mem::size_of::<State>(), tm.elapsed().as_secs_f64() * 1e9 / 5e6);
        }
        Some("tune") => tune(&t, opt("--iters").map_or(20, |x| x.parse().unwrap())),
        _ => eprintln!("catan advise|show|pieces <game.txt> | do <game.txt> \"event\" ... | undo <game.txt> [n] | answer <game.txt> <player> gives <cards> wants <cards>\ncatan analyze <board.txt> [--quick | --scale N] [--json out.json] | bench <board.txt> | selftest | people [--players N] | tune [--iters N]"),
    }
}
