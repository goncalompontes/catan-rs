//! Small fixed-width kernels. Each AVX2 version has a portable twin that performs the same
//! operations in the same order, so results are bit-identical on every machine.

/// Five resource counts in eight byte lanes: compared, added and summed as one u64.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct Cards(pub u64);
const H: u64 = 0x8080_8080_8080_8080;
const ONES: u64 = 0x0101_0101_0101_0101;
impl Cards {
    pub const fn new(a: [u8; 5]) -> Cards { Cards(a[0] as u64 | (a[1] as u64) << 8 | (a[2] as u64) << 16 | (a[3] as u64) << 24 | (a[4] as u64) << 32) }
    #[inline(always)]
    pub fn get(self, i: usize) -> u8 { (self.0 >> (8 * i)) as u8 }
    #[inline(always)]
    pub fn add(&mut self, i: usize, n: u8) { self.0 += (n as u64) << (8 * i); }
    #[inline(always)]
    pub fn sub(&mut self, i: usize, n: u8) { self.0 -= (n as u64) << (8 * i); }
    #[inline(always)]
    pub fn total(self) -> u32 { (self.0.wrapping_mul(ONES) >> 56) as u32 }
    /// every lane >= the matching lane of `c`
    #[inline(always)]
    pub fn has(self, c: Cards) -> bool { ((self.0 | H) - c.0) & H == H }
    /// some lane >= the matching lane of `c` (looks at the five real lanes only)
    #[inline(always)]
    pub fn any_ge(self, c: Cards) -> bool { ((self.0 | H) - c.0) & 0x80_8080_8080 != 0 }
    /// lane-wise max(self - c, 0)
    #[inline(always)]
    pub fn minus(self, c: Cards) -> Cards {
        let d = (self.0 | H) - c.0;
        let m = ((d & H) >> 7) * 0xFF;
        Cards(d & !H & m)
    }
    #[inline(always)]
    pub fn floats(self) -> F8 { let b = self.0.to_le_bytes(); let mut f = F8::ZERO; for i in 0..8 { f.0[i] = b[i] as f32; } f }
    pub fn arr(self) -> [u8; 5] { let b = self.0.to_le_bytes(); [b[0], b[1], b[2], b[3], b[4]] }
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct F8(pub [f32; 8]);
impl F8 { pub const ZERO: F8 = F8([0.0; 8]); }

/// Expected rounds until each of eight costs is affordable, all lanes at once.
/// f(T) is concave and increasing, so Newton from T = 0 converges from the left in a few steps.
/// `need[r][lane]`; lanes outside `live` are ignored.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(feature = "portable")))]
#[inline(always)]
pub fn eta8(hand: Cards, need: &[F8; 5], rate: &F8, inv: &F8, live: u8) -> F8 {
    use std::arch::x86_64::*;
    unsafe {
        let h = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(hand.0 as i64)));
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let sixty = _mm256_set1_ps(60.0);
        let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let mut act = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(live as i32), bits), bits));
        let mut hs = [zero; 5];
        let mut d = [zero; 5];
        let mut r = [zero; 5];
        let mut k0 = [zero; 5];
        let mut short = zero;
        let lanes = [h, _mm256_loadu_ps(rate.0.as_ptr()), _mm256_loadu_ps(inv.0.as_ptr())];
        macro_rules! lane { ($i:literal) => {{
            let ix = _mm256_set1_epi32($i);
            hs[$i] = _mm256_permutevar8x32_ps(lanes[0], ix);
            r[$i] = _mm256_permutevar8x32_ps(lanes[1], ix);
            k0[$i] = _mm256_permutevar8x32_ps(lanes[2], ix);
            d[$i] = _mm256_sub_ps(_mm256_load_ps(need[$i].0.as_ptr()), hs[$i]);
            short = _mm256_or_ps(short, _mm256_cmp_ps::<_CMP_GT_OQ>(d[$i], zero));
        }}; }
        lane!(0); lane!(1); lane!(2); lane!(3); lane!(4);
        act = _mm256_and_ps(act, short);
        let mut t = zero;
        // lanes that hit the cap return exactly 60, affordable lanes exactly 0, the rest t + 0.35
        let mut cap = zero;
        for _ in 0..7 {
            if _mm256_movemask_ps(act) == 0 { break; }
            let (mut f, mut sl) = (zero, zero);
            for i in 0..5 {
                let x = _mm256_sub_ps(d[i], _mm256_mul_ps(r[i], t));
                let k = _mm256_blendv_ps(k0[i], one, _mm256_cmp_ps::<_CMP_GT_OQ>(x, zero));
                f = _mm256_sub_ps(f, _mm256_mul_ps(x, k));
                sl = _mm256_add_ps(sl, _mm256_mul_ps(r[i], k));
            }
            act = _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(f, _mm256_set1_ps(-1e-3)), act);
            let flat = _mm256_and_ps(act, _mm256_cmp_ps::<_CMP_LT_OQ>(sl, _mm256_set1_ps(1e-4)));
            cap = _mm256_or_ps(cap, flat);
            act = _mm256_andnot_ps(flat, act);
            t = _mm256_blendv_ps(t, _mm256_sub_ps(t, _mm256_div_ps(f, sl)), act);
            let far = _mm256_and_ps(act, _mm256_cmp_ps::<_CMP_GT_OQ>(t, sixty));
            cap = _mm256_or_ps(cap, far);
            act = _mm256_andnot_ps(far, act);
        }
        let v = _mm256_blendv_ps(_mm256_add_ps(t, _mm256_set1_ps(0.35)), sixty, cap);
        let mut o = F8::ZERO;
        _mm256_store_ps(o.0.as_mut_ptr(), _mm256_and_ps(v, short));
        o
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", not(feature = "portable"))))]
#[inline(always)]
pub fn eta8(hand: Cards, need: &[F8; 5], rate: &F8, inv: &F8, live: u8) -> F8 {
    let mut o = F8::ZERO;
    for l in 0..8 {
        if live >> l & 1 == 0 { continue; }
        let mut d = [0f32; 5];
        let mut short = false;
        for i in 0..5 { d[i] = need[i].0[l] - hand.get(i) as f32; short |= d[i] > 0.0; }
        if !short { continue; }
        let mut t = 0f32;
        let mut cap = false;
        for _ in 0..7 {
            let (mut f, mut sl) = (0f32, 0f32);
            for i in 0..5 {
                let x = d[i] - rate.0[i] * t;
                let k = if x > 0.0 { 1.0 } else { inv.0[i] };
                f -= x * k;
                sl += rate.0[i] * k;
            }
            if f >= -1e-3 { break; }
            if sl < 1e-4 { cap = true; break; }
            t -= f / sl;
            if t > 60.0 { cap = true; break; }
        }
        o.0[l] = if cap { 60.0 } else { t + 0.35 };
    }
    o
}

/// Index of the largest num / (eta + t0) over the live lanes; the first one wins ties.
#[inline(always)]
pub fn best8(num: &F8, eta: &F8, t0: f32, live: u8) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(feature = "portable")))]
    unsafe {
        use std::arch::x86_64::*;
        let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let on = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(live as i32), bits), bits));
        let s = _mm256_div_ps(_mm256_load_ps(num.0.as_ptr()), _mm256_add_ps(_mm256_load_ps(eta.0.as_ptr()), _mm256_set1_ps(t0)));
        let s = _mm256_blendv_ps(_mm256_set1_ps(-1.0), s, on);
        let m = _mm256_max_ps(s, _mm256_permute2f128_ps::<1>(s, s));
        let m = _mm256_max_ps(m, _mm256_shuffle_ps::<0b01_00_11_10>(m, m));
        let m = _mm256_max_ps(m, _mm256_shuffle_ps::<0b10_11_00_01>(m, m));
        return _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(s, m)).trailing_zeros() as usize;
    }
    #[allow(unreachable_code)]
    {
        let (mut b, mut bi) = (-1f32, 8);
        for l in 0..8 { let s = num.0[l] / (eta.0[l] + t0); if live >> l & 1 == 1 && s > b { b = s; bi = l; } }
        bi
    }
}
