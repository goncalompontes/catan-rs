//! wyrand: one multiply per draw, plenty good for Monte Carlo.
#[derive(Clone, Copy)]
pub struct Rng(pub u64);
impl Rng {
    #[inline(always)]
    pub fn new(seed: u64, stream: u64) -> Rng {
        let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ stream.wrapping_mul(0xD1B54A32D192ED03));
        r.next(); r.next(); r
    }
    #[inline(always)]
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0xA0761D6478BD642F);
        let t = (self.0 as u128).wrapping_mul((self.0 ^ 0xE7037ED1A0B428DB) as u128);
        (t >> 64) as u64 ^ t as u64
    }
    #[inline(always)]
    pub fn below(&mut self, n: u32) -> u32 { (((self.next() >> 32) * n as u64) >> 32) as u32 }
    #[inline(always)]
    pub fn f(&mut self) -> f32 { (self.next() >> 40) as f32 * (1.0 / 16777216.0) }
    #[inline(always)]
    pub fn dice(&mut self) -> usize {
        const T: [u8; 36] = [2,3,3,4,4,4,5,5,5,5,6,6,6,6,6,7,7,7,7,7,7,8,8,8,8,8,9,9,9,9,10,10,10,11,11,12];
        T[self.below(36) as usize] as usize
    }
}
