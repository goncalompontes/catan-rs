//! Fixed 19-hex topology plus the parts of a position that never change during a game.
/// Corner ids follow the board's six vertical zigzag lines: id = line * 11 + height - 2.
/// Neighbours are therefore always id +- 1 (same line) and id +- 11 (next line), which lets
/// plain shifts walk the whole board at once. 54 of the 62 ids are real corners.
pub const NN: usize = 62;
/// Side ids: `i` joins corners i and i+1, `64 + i` joins corners i and i+11.
pub const NE: usize = 128;
pub const NH: usize = 19;
pub const NONE: u8 = 255;
pub const RES: [&str; 5] = ["wood", "brick", "sheep", "wheat", "ore"];
pub const PIPS: [u8; 13] = [0, 0, 1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1];

/// Hexes are numbered column by column, left to right, top to bottom (columns of 3,4,5,4,3),
/// flat-topped. Corners: E SE SW W NW NE. Sides: N NE SE S SW NW.
pub struct Topo {
    pub hex_nodes: [[u8; 6]; NH],
    pub hex_edges: [[u8; 6]; NH],
    pub node_hex: [[u8; 3]; NN],
    pub node_adj: [[u8; 3]; NN],
    pub node_edge: [[u8; 3]; NN],
    pub node_deg: [u8; NN],
    pub nbr: [u64; NN],
    pub edge_nodes: [[u8; 2]; NE],
    pub edge_nbr: [u128; NN],
    pub node_xy: [(i32, i32); NN],
    pub hex_xy: [(i32, i32); NH],
    pub valid: u64,
    pub all_edges: u128,
    pub hex_mask: [u64; NH],
    pub edge_mask: [u64; NE],
    /// adjacency padded to three entries; the filler points back at the corner itself
    pub pad_adj: [[u8; 3]; NN],
    pub pad_edge: [[u8; 3]; NN],
}

pub const CORNERS: [&str; 6] = ["E", "SE", "SW", "W", "NW", "NE"];
pub const SIDES: [&str; 6] = ["N", "NE", "SE", "S", "SW", "NW"];

impl Topo {
    pub fn new() -> Topo {
        let mut t = Topo {
            hex_nodes: [[NONE; 6]; NH], hex_edges: [[NONE; 6]; NH], node_hex: [[NONE; 3]; NN],
            node_adj: [[NONE; 3]; NN], node_edge: [[NONE; 3]; NN], node_deg: [0; NN], nbr: [0; NN],
            edge_nodes: [[NONE; 2]; NE], edge_nbr: [0; NN], node_xy: [(0, 0); NN], hex_xy: [(0, 0); NH],
            valid: 0, all_edges: 0, hex_mask: [0; NH], edge_mask: [0; NE], pad_adj: [[0; 3]; NN], pad_edge: [[0; 3]; NN],
        };
        let cols = [(3, 2), (4, 1), (5, 0), (4, 1), (3, 2)];
        let mut h = 0;
        for (c, &(n, y0)) in cols.iter().enumerate() {
            for r in 0..n {
                let (cx, cy) = (3 * c as i32, y0 + 2 * r);
                t.hex_xy[h] = (cx, cy);
                let off = [(2, 0), (1, 1), (-1, 1), (-2, 0), (-1, -1), (1, -1)];
                for (k, o) in off.iter().enumerate() {
                    let p = (cx + o.0, cy + o.1);
                    let id = ((p.0 + 2) / 3 * 11 + p.1 + 1 - 2) as usize;
                    t.node_xy[id] = p;
                    t.valid |= 1 << id;
                    t.hex_nodes[h][k] = id as u8;
                    let s = t.node_hex[id].iter().position(|x| *x == NONE).unwrap();
                    t.node_hex[id][s] = h as u8;
                }
                // side k joins corners: N(4,5) NE(5,0) SE(0,1) S(1,2) SW(2,3) NW(3,4)
                for (k, (a, b)) in [(4, 5), (5, 0), (0, 1), (1, 2), (2, 3), (3, 4)].iter().enumerate() {
                    let (a, b) = (t.hex_nodes[h][*a], t.hex_nodes[h][*b]);
                    let (a, b) = (a.min(b), a.max(b));
                    let id = if b == a + 1 { a as usize } else { assert_eq!(b, a + 11); 64 + a as usize };
                    t.edge_nodes[id] = [a, b];
                    t.all_edges |= 1 << id;
                    t.hex_edges[h][k] = id as u8;
                }
                h += 1;
            }
        }
        assert!(t.valid.count_ones() == 54 && t.all_edges.count_ones() == 72);
        for i in 0..NE {
            let [a, b] = t.edge_nodes[i];
            if a == NONE { continue; }
            for (x, y) in [(a, b), (b, a)] {
                let d = t.node_deg[x as usize] as usize;
                t.node_adj[x as usize][d] = y;
                t.node_edge[x as usize][d] = i as u8;
                t.node_deg[x as usize] += 1;
                t.nbr[x as usize] |= 1 << y;
                t.edge_nbr[x as usize] |= 1 << i;
            }
        }
        for h in 0..NH { for &n in &t.hex_nodes[h] { t.hex_mask[h] |= 1 << n; } }
        for e in 0..NE { if t.edge_nodes[e][0] != NONE { t.edge_mask[e] = 1 << t.edge_nodes[e][0] | 1 << t.edge_nodes[e][1]; } }
        for n in 0..NN { for k in 0..3 { let ok = t.node_adj[n][k] != NONE; t.pad_adj[n][k] = if ok { t.node_adj[n][k] } else { n as u8 }; t.pad_edge[n][k] = if ok { t.node_edge[n][k] } else { 0 }; } }
        t
    }
}

#[derive(Clone)]
pub struct Board {
    pub res: [u8; NH], // 0..5, 5 = desert
    pub num: [u8; NH],
    /// 0 none, 1..=5 the 2:1 port of resource-1, 6 = 3:1
    pub port: [u8; NN],
    pub by_roll: [[u8; 4]; 13],
    /// expected cards per roll
    pub node_prod: [[f32; 5]; NN],
    pub node_pips: [u8; NN],
    pub pip_f: [f32; 24],
    pub node_cnt: [[u8; 5]; NN],
    pub node_cards: [crate::simd::Cards; NN],
    /// pips per resource for every corner, one array per resource for vector code
    pub cnt_soa: [[f32; 64]; 5],
}

impl Board {
    pub fn finish(&mut self, t: &Topo) {
        self.by_roll = [[NONE; 4]; 13];
        for h in 0..NH { self.pip_f[h] = PIPS[self.num[h] as usize] as f32; }
        for h in 0..NH {
            if self.res[h] < 5 {
                let r = &mut self.by_roll[self.num[h] as usize];
                let i = r.iter().position(|x| *x == NONE).expect("at most 4 hexes per number");
                r[i] = h as u8;
            }
        }
        for n in 0..NN {
            self.node_prod[n] = [0.0; 5];
            self.node_pips[n] = 0;
            self.node_cnt[n] = [0; 5];
            for &h in &t.node_hex[n] {
                if h != NONE && self.res[h as usize] < 5 {
                    let p = PIPS[self.num[h as usize] as usize];
                    self.node_prod[n][self.res[h as usize] as usize] += p as f32 / 36.0;
                    self.node_pips[n] += p;
                    self.node_cnt[n][self.res[h as usize] as usize] += p;
                }
            }
            self.node_cards[n] = crate::simd::Cards::new(self.node_cnt[n]);
            for i in 0..5 { self.cnt_soa[i][n] = self.node_cnt[n][i] as f32; }
        }
    }
    pub fn empty() -> Board {
        Board { res: [5; NH], num: [0; NH], port: [0; NN], by_roll: [[NONE; 4]; 13], node_prod: [[0.0; 5]; NN], node_pips: [0; NN], pip_f: [0.0; 24], node_cnt: [[0; 5]; NN], node_cards: [crate::simd::Cards(0); NN], cnt_soa: [[0.0; 64]; 5] }
    }
    pub fn node_name(&self, t: &Topo, n: usize) -> String {
        let l = ["wood", "brick", "sheep", "wheat", "ore", "desert"];
        let mut v: Vec<String> = t.node_hex[n].iter().filter(|h| **h != NONE).map(|&h| {
            let h = h as usize;
            if self.res[h] == 5 { "desert".into() } else { format!("{} {}", l[self.res[h] as usize], self.num[h]) }
        }).collect();
        match self.port[n] { 0 => {} 6 => v.push("3:1 port".into()), p => v.push(format!("{} port", RES[p as usize - 1])) }
        v.join(" / ")
    }
    pub fn hex_name(&self, h: usize) -> String {
        if self.res[h] == 5 { "desert".into() } else { format!("{} {}", RES[self.res[h] as usize], self.num[h]) }
    }
}
