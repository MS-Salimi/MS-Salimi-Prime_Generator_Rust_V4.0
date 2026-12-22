/*
 * =============================================================================
 * Prime Generator (H_Fast v4.0) - Runtime SIMD Dispatch & Presieving Engine
 * =============================================================================
 *
 * Purpose of Design and Execution:
 *   Implements automatic runtime CPU feature detection (AVX-512VPOPCNTDQ + BMI2
 *   -> AVX2 -> Portable 64-bit Scalar) inside a single portable binary. Provides:
 *     - Vectorized population count (popcount_words_simd & count_bits_range).
 *     - L1d-resident Wheel-210 multi-pattern presieving (Wheel210Presieve for
 *       {11..29} in sieves/P2 and {11..53} in D_hard).
 *     - L1d-resident Odd-Only presieving (OddPresieve, 1.7 KB for {3..29})
 *       powering division-free L1d C2_high sieving.
 *     - Branchless O(1) two-level LinearPopcntSieve with fused AVX-512 / AVX2
 *       bitwise-AND + POPCNT rebuild and vectorized Hillis-Steele prefix refresh.
 *
 * Required Inputs:
 *   - Bit slices, wheel starting indices k_start, and segment bit lengths.
 *
 * Produced Outputs:
 *   - Exact population counts, presieved segment bitsets, and O(1) prefix sums.
 * =============================================================================
 */

use std::sync::OnceLock;

use crate::wheel::{phi4_u64, WHEEL_210_RES};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Active SIMD backend detected once at runtime via CPUID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdBackend {
    Avx512Vpopcntdq,
    Avx2,
    Scalar,
}

impl SimdBackend {
    pub fn description(self) -> &'static str {
        match self {
            SimdBackend::Avx512Vpopcntdq => {
                "AVX-512 (Runtime Dispatched: 512-bit Presieving, Hardware VPOPCNTDQ & BMI2)"
            }
            SimdBackend::Avx2 => {
                "AVX2 (Runtime Dispatched: 256-bit Presieving, PSHUFB POPCNT & Hillis-Steele Prefix)"
            }
            SimdBackend::Scalar => "Portable 64-Bit Scalar (Runtime Dispatched: u64::count_ones)",
        }
    }
}

pub fn get_simd_backend() -> SimdBackend {
    static BACKEND: OnceLock<SimdBackend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
                && std::arch::is_x86_feature_detected!("bmi2")
            {
                return SimdBackend::Avx512Vpopcntdq;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("popcnt")
            {
                return SimdBackend::Avx2;
            }
        }
        SimdBackend::Scalar
    })
}

/// Keeps the lowest `nbits` (0 <= nbits < 64) of `word`.
#[inline(always)]
pub fn mask_low_bits(word: u64, nbits: u32) -> u64 {
    word & ((1u64 << nbits) - 1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn popcount_words_avx512(ptr: *const u64, n_words: usize) -> u64 {
    let mut i = 0usize;
    let mut acc = _mm512_setzero_si512();
    while i + 8 <= n_words {
        let v = core::ptr::read_unaligned(ptr.add(i) as *const __m512i);
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(v));
        i += 8;
    }
    let mut lanes = [0u64; 8];
    core::ptr::write_unaligned(lanes.as_mut_ptr() as *mut __m512i, acc);
    let mut total: u64 = lanes.iter().sum();
    while i < n_words {
        total += (*ptr.add(i)).count_ones() as u64;
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn popcount_words_avx2(ptr: *const u64, n_words: usize) -> u64 {
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0F_i8);
    let zero = _mm256_setzero_si256();
    let mut acc_total = _mm256_setzero_si256();

    let vec_end = n_words & !3usize;
    let mut i = 0usize;
    while i < vec_end {
        let mut acc8 = _mm256_setzero_si256();
        let chunk_end = vec_end.min(i + 120);
        while i < chunk_end {
            let v = core::ptr::read_unaligned(ptr.add(i) as *const __m256i);
            let lo = _mm256_and_si256(v, low_mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
            let c = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
            acc8 = _mm256_add_epi8(acc8, c);
            i += 4;
        }
        acc_total = _mm256_add_epi64(acc_total, _mm256_sad_epu8(acc8, zero));
    }

    let mut lanes = [0u64; 4];
    core::ptr::write_unaligned(lanes.as_mut_ptr() as *mut __m256i, acc_total);
    let mut total: u64 = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    while i < n_words {
        total += (*ptr.add(i)).count_ones() as u64;
        i += 1;
    }
    total
}

/// Counts all 1-bits across a contiguous slice of u64 words using runtime SIMD dispatch.
#[inline]
pub fn popcount_words_simd(words: &[u64]) -> u64 {
    let n = words.len();
    #[cfg(target_arch = "x86_64")]
    if n >= 8 {
        match get_simd_backend() {
            SimdBackend::Avx512Vpopcntdq => unsafe {
                return popcount_words_avx512(words.as_ptr(), n);
            },
            SimdBackend::Avx2 => unsafe {
                return popcount_words_avx2(words.as_ptr(), n);
            },
            SimdBackend::Scalar => {}
        }
    }
    let mut total = 0u64;
    for &w in words {
        total += w.count_ones() as u64;
    }
    total
}

/// Counts active bits in the half-open bit range [from, to) using runtime SIMD POPCNT.
#[inline]
pub fn count_bits_range(bits: &[u64], from: usize, to: usize) -> u64 {
    if from >= to {
        return 0;
    }
    let w_from = from >> 6;
    let b_from = from & 63;
    let w_to = to >> 6;
    let b_to = to & 63;

    if w_from == w_to {
        let mask = ((1u64 << (b_to - b_from)) - 1) << b_from;
        return (bits[w_from] & mask).count_ones() as u64;
    }

    let mut total = (bits[w_from] & (!0u64 << b_from)).count_ones() as u64;
    if w_to > w_from + 1 {
        total += popcount_words_simd(&bits[(w_from + 1)..w_to]);
    }
    if b_to != 0 {
        total += (bits[w_to] & ((1u64 << b_to) - 1)).count_ones() as u64;
    }
    total
}

/// Builds word prefix sums `word_pref[w] = sum_{i < w} popcount(bits[i])` using AVX-512 when available.
pub fn build_word_prefix_simd(bits: &[u64], word_pref: &mut Vec<u32>) -> u32 {
    let nw = bits.len();
    word_pref.resize(nw + 1, 0);
    let mut acc = 0u32;
    let mut w = 0usize;

    #[cfg(target_arch = "x86_64")]
    if nw >= 8 && get_simd_backend() == SimdBackend::Avx512Vpopcntdq {
        unsafe {
            build_word_prefix_avx512(bits.as_ptr(), word_pref.as_mut_ptr(), nw, &mut w, &mut acc);
        }
    }

    while w < nw {
        word_pref[w] = acc;
        acc += bits[w].count_ones();
        w += 1;
    }
    word_pref[nw] = acc;
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn build_word_prefix_avx512(
    bptr: *const u64,
    pref: *mut u32,
    nw: usize,
    w_out: &mut usize,
    acc_out: &mut u32,
) {
    let mut w = 0usize;
    let mut acc = 0u32;
    let mut cc = [0u64; 8];
    while w + 8 <= nw {
        let v = core::ptr::read_unaligned(bptr.add(w) as *const __m512i);
        let c64 = _mm512_popcnt_epi64(v);
        core::ptr::write_unaligned(cc.as_mut_ptr() as *mut __m512i, c64);
        for k in 0..8 {
            *pref.add(w + k) = acc;
            acc += cc[k] as u32;
        }
        w += 8;
    }
    *w_out = w;
    *acc_out = acc;
}

pub struct PeriodicBitPattern {
    pub period_bytes: usize,
    pub period_bits: usize,
    pub data: Vec<u8>,
}

impl PeriodicBitPattern {
    pub fn build_w210(primes: &[u32]) -> Self {
        let mut prod = 1u64;
        for &p in primes {
            prod *= p as u64;
        }
        let period_bytes = (6 * prod) as usize;
        let period_bits = period_bytes * 8;
        let mut data = vec![0xFFu8; period_bytes + 128];

        for w in 0..(prod as usize) {
            let base = (w as u64) * 210;
            for (r, &res) in WHEEL_210_RES.iter().enumerate() {
                let val = base + (res as u64);
                let mut div = false;
                for &p in primes {
                    if val % (p as u64) == 0 {
                        div = true;
                        break;
                    }
                }
                if div {
                    let bit_idx = w * 48 + r;
                    data[bit_idx >> 3] &= !(1u8 << (bit_idx & 7));
                }
            }
        }
        for i in 0..128 {
            data[period_bytes + i] = data[i % period_bytes];
        }
        Self {
            period_bytes,
            period_bits,
            data,
        }
    }

    pub fn build_odd(primes: &[u32]) -> Self {
        let mut prod = 1u64;
        for &p in primes {
            prod *= p as u64;
        }
        let period_bytes = prod as usize;
        let period_bits = period_bytes * 8;
        let mut data = vec![0xFFu8; period_bytes + 128];

        for bit_idx in 0..period_bits {
            let val = 2u64 * (bit_idx as u64) + 1;
            for &p in primes {
                if val % (p as u64) == 0 {
                    data[bit_idx >> 3] &= !(1u8 << (bit_idx & 7));
                    break;
                }
            }
        }
        for i in 0..128 {
            data[period_bytes + i] = data[i % period_bytes];
        }
        Self {
            period_bytes,
            period_bits,
            data,
        }
    }

    #[inline(always)]
    pub fn load_u64_shifted(&self, byte_off: usize, bit_shift: u32) -> u64 {
        let lo = u64::from_le_bytes(
            self.data[byte_off..byte_off + 8]
                .try_into()
                .expect("slice len 8"),
        );
        if bit_shift == 0 {
            return lo;
        }
        let hi = u64::from_le_bytes(
            self.data[byte_off + 8..byte_off + 16]
                .try_into()
                .expect("slice len 8"),
        );
        (lo >> bit_shift) | (hi << (64 - bit_shift))
    }
}

pub struct Wheel210Presieve {
    pub p11_13: PeriodicBitPattern,
    pub p17: PeriodicBitPattern,
    pub p17_19: PeriodicBitPattern,
    pub p23_29: PeriodicBitPattern,
    pub d_hard_single: Vec<PeriodicBitPattern>,
}

impl Wheel210Presieve {
    pub const DHARD_PRESIEVE_MAX_B: u64 = 16;
    pub const FULL_PRESIEVE_MAX_P: u64 = 29;

    fn new() -> Self {
        let d_primes = [19u32, 23, 29, 31, 37, 41, 43, 47, 53];
        let d_hard_single = d_primes
            .iter()
            .map(|&p| PeriodicBitPattern::build_w210(&[p]))
            .collect();
        Self {
            p11_13: PeriodicBitPattern::build_w210(&[11, 13]),
            p17: PeriodicBitPattern::build_w210(&[17]),
            p17_19: PeriodicBitPattern::build_w210(&[17, 19]),
            p23_29: PeriodicBitPattern::build_w210(&[23, 29]),
            d_hard_single,
        }
    }

    #[inline(always)]
    pub fn d_hard_pattern(&self, b: u64) -> &PeriodicBitPattern {
        &self.d_hard_single[(b - 8) as usize]
    }

    pub fn fill_presieve_11_to_29(&self, k_start: u128, size: usize, bits: &mut Vec<u64>) {
        if size == 0 {
            bits.clear();
            return;
        }
        let num_words = (size + 63) >> 6;
        bits.resize(num_words, 0);

        let per1 = self.p11_13.period_bytes;
        let per2 = self.p17_19.period_bytes;
        let per3 = self.p23_29.period_bytes;

        let bit_shift = (k_start & 7) as u32;
        let mut o1 = ((k_start % (self.p11_13.period_bits as u128)) as usize) >> 3;
        let mut o2 = ((k_start % (self.p17_19.period_bits as u128)) as usize) >> 3;
        let mut o3 = ((k_start % (self.p23_29.period_bits as u128)) as usize) >> 3;

        let mut w = 0usize;
        #[cfg(target_arch = "x86_64")]
        match get_simd_backend() {
            SimdBackend::Avx512Vpopcntdq => unsafe {
                fill_3pat_avx512(
                    &self.p11_13.data,
                    per1,
                    &mut o1,
                    &self.p17_19.data,
                    per2,
                    &mut o2,
                    &self.p23_29.data,
                    per3,
                    &mut o3,
                    bit_shift,
                    bits.as_mut_ptr(),
                    num_words,
                    &mut w,
                );
            },
            SimdBackend::Avx2 => unsafe {
                fill_3pat_avx2(
                    &self.p11_13.data,
                    per1,
                    &mut o1,
                    &self.p17_19.data,
                    per2,
                    &mut o2,
                    &self.p23_29.data,
                    per3,
                    &mut o3,
                    bit_shift,
                    bits.as_mut_ptr(),
                    num_words,
                    &mut w,
                );
            },
            SimdBackend::Scalar => {}
        }

        while w < num_words {
            bits[w] = self.p11_13.load_u64_shifted(o1, bit_shift)
                & self.p17_19.load_u64_shifted(o2, bit_shift)
                & self.p23_29.load_u64_shifted(o3, bit_shift);
            o1 += 8;
            if o1 >= per1 {
                o1 -= per1;
            }
            o2 += 8;
            if o2 >= per2 {
                o2 -= per2;
            }
            o3 += 8;
            if o3 >= per3 {
                o3 -= per3;
            }
            w += 1;
        }

        let rem = size & 63;
        if rem != 0 {
            bits[num_words - 1] &= (1u64 << rem) - 1;
        }
    }

    #[inline]
    pub fn restore_small_presieved_primes(
        start_val: u128,
        high: u128,
        k_start: u128,
        bits: &mut [u64],
    ) {
        if start_val > Self::FULL_PRESIEVE_MAX_P as u128 {
            return;
        }
        for p in [11u64, 13, 17, 19, 23, 29] {
            let p128 = p as u128;
            if p128 >= start_val && p128 <= high {
                let idx = (phi4_u64(p) - 1 - (k_start as u64)) as usize;
                bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
    }
}

pub fn get_wheel210_presieve() -> &'static Wheel210Presieve {
    static PRE: OnceLock<Wheel210Presieve> = OnceLock::new();
    PRE.get_or_init(Wheel210Presieve::new)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_3pat_avx512(
    d1: &[u8],
    per1: usize,
    o1: &mut usize,
    d2: &[u8],
    per2: usize,
    o2: &mut usize,
    d3: &[u8],
    per3: usize,
    o3: &mut usize,
    bit_shift: u32,
    dst: *mut u64,
    num_words: usize,
    w_out: &mut usize,
) {
    let mut w = 0usize;
    let mut i1 = *o1;
    let mut i2 = *o2;
    let mut i3 = *o3;

    if bit_shift == 0 {
        while w + 8 <= num_words {
            let v1 = core::ptr::read_unaligned(d1.as_ptr().add(i1) as *const __m512i);
            let v2 = core::ptr::read_unaligned(d2.as_ptr().add(i2) as *const __m512i);
            let v3 = core::ptr::read_unaligned(d3.as_ptr().add(i3) as *const __m512i);
            let v = _mm512_and_si512(_mm512_and_si512(v1, v2), v3);
            core::ptr::write_unaligned(dst.add(w) as *mut __m512i, v);
            i1 += 64;
            if i1 >= per1 {
                i1 -= per1;
            }
            i2 += 64;
            if i2 >= per2 {
                i2 -= per2;
            }
            i3 += 64;
            if i3 >= per3 {
                i3 -= per3;
            }
            w += 8;
        }
    } else {
        let sr = _mm512_set1_epi64(bit_shift as i64);
        let sl = _mm512_set1_epi64((64 - bit_shift) as i64);
        while w + 8 <= num_words {
            let lo1 = core::ptr::read_unaligned(d1.as_ptr().add(i1) as *const __m512i);
            let hi1 = core::ptr::read_unaligned(d1.as_ptr().add(i1 + 8) as *const __m512i);
            let v1 = _mm512_or_si512(_mm512_srlv_epi64(lo1, sr), _mm512_sllv_epi64(hi1, sl));

            let lo2 = core::ptr::read_unaligned(d2.as_ptr().add(i2) as *const __m512i);
            let hi2 = core::ptr::read_unaligned(d2.as_ptr().add(i2 + 8) as *const __m512i);
            let v2 = _mm512_or_si512(_mm512_srlv_epi64(lo2, sr), _mm512_sllv_epi64(hi2, sl));

            let lo3 = core::ptr::read_unaligned(d3.as_ptr().add(i3) as *const __m512i);
            let hi3 = core::ptr::read_unaligned(d3.as_ptr().add(i3 + 8) as *const __m512i);
            let v3 = _mm512_or_si512(_mm512_srlv_epi64(lo3, sr), _mm512_sllv_epi64(hi3, sl));

            let v = _mm512_and_si512(_mm512_and_si512(v1, v2), v3);
            core::ptr::write_unaligned(dst.add(w) as *mut __m512i, v);
            i1 += 64;
            if i1 >= per1 {
                i1 -= per1;
            }
            i2 += 64;
            if i2 >= per2 {
                i2 -= per2;
            }
            i3 += 64;
            if i3 >= per3 {
                i3 -= per3;
            }
            w += 8;
        }
    }
    *o1 = i1;
    *o2 = i2;
    *o3 = i3;
    *w_out = w;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_3pat_avx2(
    d1: &[u8],
    per1: usize,
    o1: &mut usize,
    d2: &[u8],
    per2: usize,
    o2: &mut usize,
    d3: &[u8],
    per3: usize,
    o3: &mut usize,
    bit_shift: u32,
    dst: *mut u64,
    num_words: usize,
    w_out: &mut usize,
) {
    let mut w = 0usize;
    let mut i1 = *o1;
    let mut i2 = *o2;
    let mut i3 = *o3;

    if bit_shift == 0 {
        while w + 4 <= num_words {
            let v1 = core::ptr::read_unaligned(d1.as_ptr().add(i1) as *const __m256i);
            let v2 = core::ptr::read_unaligned(d2.as_ptr().add(i2) as *const __m256i);
            let v3 = core::ptr::read_unaligned(d3.as_ptr().add(i3) as *const __m256i);
            let v = _mm256_and_si256(_mm256_and_si256(v1, v2), v3);
            core::ptr::write_unaligned(dst.add(w) as *mut __m256i, v);
            i1 += 32;
            if i1 >= per1 {
                i1 -= per1;
            }
            i2 += 32;
            if i2 >= per2 {
                i2 -= per2;
            }
            i3 += 32;
            if i3 >= per3 {
                i3 -= per3;
            }
            w += 4;
        }
    } else {
        let sr = _mm256_set1_epi64x(bit_shift as i64);
        let sl = _mm256_set1_epi64x((64 - bit_shift) as i64);
        while w + 4 <= num_words {
            let lo1 = core::ptr::read_unaligned(d1.as_ptr().add(i1) as *const __m256i);
            let hi1 = core::ptr::read_unaligned(d1.as_ptr().add(i1 + 8) as *const __m256i);
            let v1 = _mm256_or_si256(_mm256_srlv_epi64(lo1, sr), _mm256_sllv_epi64(hi1, sl));

            let lo2 = core::ptr::read_unaligned(d2.as_ptr().add(i2) as *const __m256i);
            let hi2 = core::ptr::read_unaligned(d2.as_ptr().add(i2 + 8) as *const __m256i);
            let v2 = _mm256_or_si256(_mm256_srlv_epi64(lo2, sr), _mm256_sllv_epi64(hi2, sl));

            let lo3 = core::ptr::read_unaligned(d3.as_ptr().add(i3) as *const __m256i);
            let hi3 = core::ptr::read_unaligned(d3.as_ptr().add(i3 + 8) as *const __m256i);
            let v3 = _mm256_or_si256(_mm256_srlv_epi64(lo3, sr), _mm256_sllv_epi64(hi3, sl));

            let v = _mm256_and_si256(_mm256_and_si256(v1, v2), v3);
            core::ptr::write_unaligned(dst.add(w) as *mut __m256i, v);
            i1 += 32;
            if i1 >= per1 {
                i1 -= per1;
            }
            i2 += 32;
            if i2 >= per2 {
                i2 -= per2;
            }
            i3 += 32;
            if i3 >= per3 {
                i3 -= per3;
            }
            w += 4;
        }
    }
    *o1 = i1;
    *o2 = i2;
    *o3 = i3;
    *w_out = w;
}

pub struct OddPresieve {
    pub p3_5_7: PeriodicBitPattern,
    pub p11_13: PeriodicBitPattern,
    pub p17_19: PeriodicBitPattern,
    pub p23_29: PeriodicBitPattern,
}

impl OddPresieve {
    pub const MAX_PRESIEVE_P: u64 = 29;

    fn new() -> Self {
        Self {
            p3_5_7: PeriodicBitPattern::build_odd(&[3, 5, 7]),
            p11_13: PeriodicBitPattern::build_odd(&[11, 13]),
            p17_19: PeriodicBitPattern::build_odd(&[17, 19]),
            p23_29: PeriodicBitPattern::build_odd(&[23, 29]),
        }
    }

    pub fn fill_presieve_3_to_29(&self, bit_start: u64, num_odds: usize, bits: &mut Vec<u64>) {
        if num_odds == 0 {
            bits.clear();
            return;
        }
        let num_words = (num_odds + 63) >> 6;
        bits.resize(num_words + 1, 0);
        bits[num_words] = 0;

        let per1 = self.p3_5_7.period_bytes;
        let per2 = self.p11_13.period_bytes;
        let per3 = self.p17_19.period_bytes;
        let per4 = self.p23_29.period_bytes;

        let bit_shift = (bit_start & 7) as u32;
        let mut o1 = ((bit_start % (self.p3_5_7.period_bits as u64)) as usize) >> 3;
        let mut o2 = ((bit_start % (self.p11_13.period_bits as u64)) as usize) >> 3;
        let mut o3 = ((bit_start % (self.p17_19.period_bits as u64)) as usize) >> 3;
        let mut o4 = ((bit_start % (self.p23_29.period_bits as u64)) as usize) >> 3;

        let mut w = 0usize;
        #[cfg(target_arch = "x86_64")]
        match get_simd_backend() {
            SimdBackend::Avx512Vpopcntdq => unsafe {
                fill_4pat_avx512(
                    &self.p3_5_7.data,
                    per1,
                    &mut o1,
                    &self.p11_13.data,
                    per2,
                    &mut o2,
                    &self.p17_19.data,
                    per3,
                    &mut o3,
                    &self.p23_29.data,
                    per4,
                    &mut o4,
                    bit_shift,
                    bits.as_mut_ptr(),
                    num_words,
                    &mut w,
                );
            },
            SimdBackend::Avx2 => unsafe {
                fill_4pat_avx2(
                    &self.p3_5_7.data,
                    per1,
                    &mut o1,
                    &self.p11_13.data,
                    per2,
                    &mut o2,
                    &self.p17_19.data,
                    per3,
                    &mut o3,
                    &self.p23_29.data,
                    per4,
                    &mut o4,
                    bit_shift,
                    bits.as_mut_ptr(),
                    num_words,
                    &mut w,
                );
            },
            SimdBackend::Scalar => {}
        }

        while w < num_words {
            bits[w] = self.p3_5_7.load_u64_shifted(o1, bit_shift)
                & self.p11_13.load_u64_shifted(o2, bit_shift)
                & self.p17_19.load_u64_shifted(o3, bit_shift)
                & self.p23_29.load_u64_shifted(o4, bit_shift);
            o1 += 8;
            if o1 >= per1 {
                o1 -= per1;
            }
            o2 += 8;
            if o2 >= per2 {
                o2 -= per2;
            }
            o3 += 8;
            if o3 >= per3 {
                o3 -= per3;
            }
            o4 += 8;
            if o4 >= per4 {
                o4 -= per4;
            }
            w += 1;
        }

        let rem = num_odds & 63;
        if rem != 0 {
            bits[num_words - 1] &= (1u64 << rem) - 1;
        }
    }

    #[inline]
    pub fn restore_small_odd_primes(odd_lo: u64, odd_hi: u64, bits: &mut [u64]) {
        if odd_lo > Self::MAX_PRESIEVE_P {
            return;
        }
        if odd_lo == 1 {
            bits[0] &= !1u64;
        }
        for p in [3u64, 5, 7, 11, 13, 17, 19, 23, 29] {
            if p >= odd_lo && p <= odd_hi {
                let idx = ((p - odd_lo) >> 1) as usize;
                bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
    }
}

pub fn get_odd_presieve() -> &'static OddPresieve {
    static PRE: OnceLock<OddPresieve> = OnceLock::new();
    PRE.get_or_init(OddPresieve::new)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_4pat_avx512(
    d1: &[u8],
    per1: usize,
    o1: &mut usize,
    d2: &[u8],
    per2: usize,
    o2: &mut usize,
    d3: &[u8],
    per3: usize,
    o3: &mut usize,
    d4: &[u8],
    per4: usize,
    o4: &mut usize,
    bit_shift: u32,
    dst: *mut u64,
    num_words: usize,
    w_out: &mut usize,
) {
    let mut w = 0usize;
    let mut i1 = *o1;
    let mut i2 = *o2;
    let mut i3 = *o3;
    let mut i4 = *o4;

    if bit_shift == 0 {
        while w + 8 <= num_words {
            let v1 = core::ptr::read_unaligned(d1.as_ptr().add(i1) as *const __m512i);
            let v2 = core::ptr::read_unaligned(d2.as_ptr().add(i2) as *const __m512i);
            let v3 = core::ptr::read_unaligned(d3.as_ptr().add(i3) as *const __m512i);
            let v4 = core::ptr::read_unaligned(d4.as_ptr().add(i4) as *const __m512i);
            let v = _mm512_and_si512(_mm512_and_si512(v1, v2), _mm512_and_si512(v3, v4));
            core::ptr::write_unaligned(dst.add(w) as *mut __m512i, v);
            i1 += 64;
            if i1 >= per1 {
                i1 -= per1;
            }
            i2 += 64;
            if i2 >= per2 {
                i2 -= per2;
            }
            i3 += 64;
            if i3 >= per3 {
                i3 -= per3;
            }
            i4 += 64;
            if i4 >= per4 {
                i4 -= per4;
            }
            w += 8;
        }
    } else {
        let sr = _mm512_set1_epi64(bit_shift as i64);
        let sl = _mm512_set1_epi64((64 - bit_shift) as i64);
        while w + 8 <= num_words {
            let lo1 = core::ptr::read_unaligned(d1.as_ptr().add(i1) as *const __m512i);
            let hi1 = core::ptr::read_unaligned(d1.as_ptr().add(i1 + 8) as *const __m512i);
            let v1 = _mm512_or_si512(_mm512_srlv_epi64(lo1, sr), _mm512_sllv_epi64(hi1, sl));

            let lo2 = core::ptr::read_unaligned(d2.as_ptr().add(i2) as *const __m512i);
            let hi2 = core::ptr::read_unaligned(d2.as_ptr().add(i2 + 8) as *const __m512i);
            let v2 = _mm512_or_si512(_mm512_srlv_epi64(lo2, sr), _mm512_sllv_epi64(hi2, sl));

            let lo3 = core::ptr::read_unaligned(d3.as_ptr().add(i3) as *const __m512i);
            let hi3 = core::ptr::read_unaligned(d3.as_ptr().add(i3 + 8) as *const __m512i);
            let v3 = _mm512_or_si512(_mm512_srlv_epi64(lo3, sr), _mm512_sllv_epi64(hi3, sl));

            let lo4 = core::ptr::read_unaligned(d4.as_ptr().add(i4) as *const __m512i);
            let hi4 = core::ptr::read_unaligned(d4.as_ptr().add(i4 + 8) as *const __m512i);
            let v4 = _mm512_or_si512(_mm512_srlv_epi64(lo4, sr), _mm512_sllv_epi64(hi4, sl));

            let v = _mm512_and_si512(_mm512_and_si512(v1, v2), _mm512_and_si512(v3, v4));
            core::ptr::write_unaligned(dst.add(w) as *mut __m512i, v);
            i1 += 64;
            if i1 >= per1 {
                i1 -= per1;
            }
            i2 += 64;
            if i2 >= per2 {
                i2 -= per2;
            }
            i3 += 64;
            if i3 >= per3 {
                i3 -= per3;
            }
            i4 += 64;
            if i4 >= per4 {
                i4 -= per4;
            }
            w += 8;
        }
    }
    *o1 = i1;
    *o2 = i2;
    *o3 = i3;
    *o4 = i4;
    *w_out = w;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_4pat_avx2(
    d1: &[u8],
    per1: usize,
    o1: &mut usize,
    d2: &[u8],
    per2: usize,
    o2: &mut usize,
    d3: &[u8],
    per3: usize,
    o3: &mut usize,
    d4: &[u8],
    per4: usize,
    o4: &mut usize,
    bit_shift: u32,
    dst: *mut u64,
    num_words: usize,
    w_out: &mut usize,
) {
    let mut w = 0usize;
    let mut i1 = *o1;
    let mut i2 = *o2;
    let mut i3 = *o3;
    let mut i4 = *o4;

    if bit_shift == 0 {
        while w + 4 <= num_words {
            let v1 = core::ptr::read_unaligned(d1.as_ptr().add(i1) as *const __m256i);
            let v2 = core::ptr::read_unaligned(d2.as_ptr().add(i2) as *const __m256i);
            let v3 = core::ptr::read_unaligned(d3.as_ptr().add(i3) as *const __m256i);
            let v4 = core::ptr::read_unaligned(d4.as_ptr().add(i4) as *const __m256i);
            let v = _mm256_and_si256(_mm256_and_si256(v1, v2), _mm256_and_si256(v3, v4));
            core::ptr::write_unaligned(dst.add(w) as *mut __m256i, v);
            i1 += 32;
            if i1 >= per1 {
                i1 -= per1;
            }
            i2 += 32;
            if i2 >= per2 {
                i2 -= per2;
            }
            i3 += 32;
            if i3 >= per3 {
                i3 -= per3;
            }
            i4 += 32;
            if i4 >= per4 {
                i4 -= per4;
            }
            w += 4;
        }
    } else {
        let sr = _mm256_set1_epi64x(bit_shift as i64);
        let sl = _mm256_set1_epi64x((64 - bit_shift) as i64);
        while w + 4 <= num_words {
            let lo1 = core::ptr::read_unaligned(d1.as_ptr().add(i1) as *const __m256i);
            let hi1 = core::ptr::read_unaligned(d1.as_ptr().add(i1 + 8) as *const __m256i);
            let v1 = _mm256_or_si256(_mm256_srlv_epi64(lo1, sr), _mm256_sllv_epi64(hi1, sl));

            let lo2 = core::ptr::read_unaligned(d2.as_ptr().add(i2) as *const __m256i);
            let hi2 = core::ptr::read_unaligned(d2.as_ptr().add(i2 + 8) as *const __m256i);
            let v2 = _mm256_or_si256(_mm256_srlv_epi64(lo2, sr), _mm256_sllv_epi64(hi2, sl));

            let lo3 = core::ptr::read_unaligned(d3.as_ptr().add(i3) as *const __m256i);
            let hi3 = core::ptr::read_unaligned(d3.as_ptr().add(i3 + 8) as *const __m256i);
            let v3 = _mm256_or_si256(_mm256_srlv_epi64(lo3, sr), _mm256_sllv_epi64(hi3, sl));

            let lo4 = core::ptr::read_unaligned(d4.as_ptr().add(i4) as *const __m256i);
            let hi4 = core::ptr::read_unaligned(d4.as_ptr().add(i4 + 8) as *const __m256i);
            let v4 = _mm256_or_si256(_mm256_srlv_epi64(lo4, sr), _mm256_sllv_epi64(hi4, sl));

            let v = _mm256_and_si256(_mm256_and_si256(v1, v2), _mm256_and_si256(v3, v4));
            core::ptr::write_unaligned(dst.add(w) as *mut __m256i, v);
            i1 += 32;
            if i1 >= per1 {
                i1 -= per1;
            }
            i2 += 32;
            if i2 >= per2 {
                i2 -= per2;
            }
            i3 += 32;
            if i3 >= per3 {
                i3 -= per3;
            }
            i4 += 32;
            if i4 >= per4 {
                i4 -= per4;
            }
            w += 4;
        }
    }
    *o1 = i1;
    *o2 = i2;
    *o3 = i3;
    *o4 = i4;
    *w_out = w;
}

#[derive(Default)]
pub struct LinearPopcntSieve {
    num_bits: usize,
    num_words: usize,
    dirty_min_w: usize,
    alive_cnt: u32,
    bits: Vec<u64>,
    word_cnt: Vec<u8>,
    word_prefix: Vec<u32>,
}

impl LinearPopcntSieve {
    pub fn reset_presieved_11_13_17(&mut self, k_start: u128, num_bits: usize) {
        let pre = get_wheel210_presieve();
        self.num_bits = num_bits;
        self.num_words = (num_bits + 63) >> 6;
        self.bits.resize(self.num_words + 1, 0);
        self.bits[self.num_words] = 0;
        self.word_cnt.resize(self.num_words, 0);
        self.word_prefix.resize(self.num_words + 1, 0);

        let per1 = pre.p11_13.period_bytes;
        let per2 = pre.p17.period_bytes;
        let mut o1 = ((k_start % (pre.p11_13.period_bits as u128)) as usize) >> 3;
        let mut o2 = ((k_start % (pre.p17.period_bits as u128)) as usize) >> 3;

        let rem_bits = num_bits & 63;
        let full_words = if rem_bits != 0 && self.num_words > 0 {
            self.num_words - 1
        } else {
            self.num_words
        };

        let mut acc = 0u32;
        let mut w = 0usize;

        #[cfg(target_arch = "x86_64")]
        match get_simd_backend() {
            SimdBackend::Avx512Vpopcntdq => unsafe {
                reset_11_13_17_avx512(
                    &pre.p11_13.data,
                    per1,
                    &mut o1,
                    &pre.p17.data,
                    per2,
                    &mut o2,
                    self.bits.as_mut_ptr(),
                    self.word_cnt.as_mut_ptr(),
                    self.word_prefix.as_mut_ptr(),
                    full_words,
                    &mut w,
                    &mut acc,
                );
            },
            SimdBackend::Avx2 => unsafe {
                reset_11_13_17_avx2(
                    &pre.p11_13.data,
                    per1,
                    &mut o1,
                    &pre.p17.data,
                    per2,
                    &mut o2,
                    self.bits.as_mut_ptr(),
                    self.word_cnt.as_mut_ptr(),
                    self.word_prefix.as_mut_ptr(),
                    full_words,
                    &mut w,
                    &mut acc,
                );
            },
            SimdBackend::Scalar => {}
        }

        while w < self.num_words {
            let mut word = pre.p11_13.load_u64_shifted(o1, 0) & pre.p17.load_u64_shifted(o2, 0);
            if w + 1 == self.num_words && rem_bits != 0 {
                word &= (1u64 << rem_bits) - 1;
            }
            self.bits[w] = word;
            self.word_prefix[w] = acc;
            let c = word.count_ones() as u8;
            self.word_cnt[w] = c;
            acc += c as u32;

            o1 += 8;
            if o1 >= per1 {
                o1 -= per1;
            }
            o2 += 8;
            if o2 >= per2 {
                o2 -= per2;
            }
            w += 1;
        }

        self.word_prefix[self.num_words] = acc;
        self.alive_cnt = acc;
        self.dirty_min_w = self.num_words;
    }

    pub fn apply_pattern_and_rebuild(&mut self, pat: &PeriodicBitPattern, k_start: u128) {
        let per = pat.period_bytes;
        let mut o = ((k_start % (pat.period_bits as u128)) as usize) >> 3;

        let rem_bits = self.num_bits & 63;
        let full_words = if rem_bits != 0 && self.num_words > 0 {
            self.num_words - 1
        } else {
            self.num_words
        };

        let mut acc = 0u32;
        let mut w = 0usize;

        #[cfg(target_arch = "x86_64")]
        match get_simd_backend() {
            SimdBackend::Avx512Vpopcntdq => unsafe {
                apply_pat_avx512(
                    &pat.data,
                    per,
                    &mut o,
                    self.bits.as_mut_ptr(),
                    self.word_cnt.as_mut_ptr(),
                    self.word_prefix.as_mut_ptr(),
                    full_words,
                    &mut w,
                    &mut acc,
                );
            },
            SimdBackend::Avx2 => unsafe {
                apply_pat_avx2(
                    &pat.data,
                    per,
                    &mut o,
                    self.bits.as_mut_ptr(),
                    self.word_cnt.as_mut_ptr(),
                    self.word_prefix.as_mut_ptr(),
                    full_words,
                    &mut w,
                    &mut acc,
                );
            },
            SimdBackend::Scalar => {}
        }

        while w < self.num_words {
            let mut word = self.bits[w] & pat.load_u64_shifted(o, 0);
            if w + 1 == self.num_words && rem_bits != 0 {
                word &= (1u64 << rem_bits) - 1;
            }
            self.bits[w] = word;
            self.word_prefix[w] = acc;
            let c = word.count_ones() as u8;
            self.word_cnt[w] = c;
            acc += c as u32;

            o += 8;
            if o >= per {
                o -= per;
            }
            w += 1;
        }

        self.word_prefix[self.num_words] = acc;
        self.alive_cnt = acc;
        self.dirty_min_w = self.num_words;
    }

    #[inline(always)]
    pub fn clear_bit(&mut self, idx: usize) {
        let w = idx >> 6;
        let b = (idx & 63) as u32;
        let old = self.bits[w];
        self.bits[w] = old & !(1u64 << b);
        let dec = ((old >> b) & 1) as u8;
        self.word_cnt[w] -= dec;
        self.alive_cnt -= dec as u32;
        if w < self.dirty_min_w {
            self.dirty_min_w = w;
        }
    }

    #[inline]
    pub fn ensure_prefix(&mut self) {
        if self.dirty_min_w >= self.num_words {
            return;
        }
        let mut w = self.dirty_min_w;
        let mut acc = self.word_prefix[w];

        #[cfg(target_arch = "x86_64")]
        if self.num_words - w >= 8 && get_simd_backend() != SimdBackend::Scalar {
            unsafe {
                prefix_u8_to_u32_avx2(
                    self.word_cnt.as_ptr(),
                    self.word_prefix.as_mut_ptr(),
                    self.num_words,
                    &mut w,
                    &mut acc,
                );
            }
        }

        while w < self.num_words {
            self.word_prefix[w] = acc;
            acc += self.word_cnt[w] as u32;
            w += 1;
        }
        self.word_prefix[self.num_words] = acc;
        self.dirty_min_w = self.num_words;
    }

    #[inline(always)]
    pub fn prefix_sum(&self, pos: usize) -> u32 {
        let w = pos >> 6;
        let b = (pos & 63) as u32;
        self.word_prefix[w] + mask_low_bits(self.bits[w], b).count_ones()
    }

    #[inline(always)]
    pub fn alive(&self) -> u32 {
        self.alive_cnt
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
#[allow(clippy::too_many_arguments)]
unsafe fn reset_11_13_17_avx512(
    d1: &[u8],
    per1: usize,
    o1: &mut usize,
    d2: &[u8],
    per2: usize,
    o2: &mut usize,
    dst: *mut u64,
    cnt_ptr: *mut u8,
    pref_ptr: *mut u32,
    full_words: usize,
    w_out: &mut usize,
    acc_out: &mut u32,
) {
    let mut w = 0usize;
    let mut acc = 0u32;
    let mut i1 = *o1;
    let mut i2 = *o2;
    let mut cc = [0u64; 8];

    while w + 8 <= full_words {
        let v1 = core::ptr::read_unaligned(d1.as_ptr().add(i1) as *const __m512i);
        let v2 = core::ptr::read_unaligned(d2.as_ptr().add(i2) as *const __m512i);
        let v = _mm512_and_si512(v1, v2);
        core::ptr::write_unaligned(dst.add(w) as *mut __m512i, v);
        let c64 = _mm512_popcnt_epi64(v);
        core::ptr::write_unaligned(cc.as_mut_ptr() as *mut __m512i, c64);
        for k in 0..8 {
            *pref_ptr.add(w + k) = acc;
            *cnt_ptr.add(w + k) = cc[k] as u8;
            acc += cc[k] as u32;
        }
        i1 += 64;
        if i1 >= per1 {
            i1 -= per1;
        }
        i2 += 64;
        if i2 >= per2 {
            i2 -= per2;
        }
        w += 8;
    }
    *o1 = i1;
    *o2 = i2;
    *w_out = w;
    *acc_out = acc;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn reset_11_13_17_avx2(
    d1: &[u8],
    per1: usize,
    o1: &mut usize,
    d2: &[u8],
    per2: usize,
    o2: &mut usize,
    dst: *mut u64,
    cnt_ptr: *mut u8,
    pref_ptr: *mut u32,
    full_words: usize,
    w_out: &mut usize,
    acc_out: &mut u32,
) {
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0F_i8);
    let zero = _mm256_setzero_si256();
    let mut cc = [0u64; 4];

    let mut w = 0usize;
    let mut acc = 0u32;
    let mut i1 = *o1;
    let mut i2 = *o2;

    while w + 4 <= full_words {
        let v1 = core::ptr::read_unaligned(d1.as_ptr().add(i1) as *const __m256i);
        let v2 = core::ptr::read_unaligned(d2.as_ptr().add(i2) as *const __m256i);
        let v = _mm256_and_si256(v1, v2);
        core::ptr::write_unaligned(dst.add(w) as *mut __m256i, v);

        let lo = _mm256_and_si256(v, low_mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        let c8 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
        let c64 = _mm256_sad_epu8(c8, zero);
        core::ptr::write_unaligned(cc.as_mut_ptr() as *mut __m256i, c64);

        for k in 0..4 {
            *pref_ptr.add(w + k) = acc;
            *cnt_ptr.add(w + k) = cc[k] as u8;
            acc += cc[k] as u32;
        }
        i1 += 32;
        if i1 >= per1 {
            i1 -= per1;
        }
        i2 += 32;
        if i2 >= per2 {
            i2 -= per2;
        }
        w += 4;
    }
    *o1 = i1;
    *o2 = i2;
    *w_out = w;
    *acc_out = acc;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_pat_avx512(
    pat: &[u8],
    per: usize,
    o: &mut usize,
    dst: *mut u64,
    cnt_ptr: *mut u8,
    pref_ptr: *mut u32,
    full_words: usize,
    w_out: &mut usize,
    acc_out: &mut u32,
) {
    let mut w = 0usize;
    let mut acc = 0u32;
    let mut idx = *o;
    let mut cc = [0u64; 8];

    while w + 8 <= full_words {
        let cur = core::ptr::read_unaligned(dst.add(w) as *const __m512i);
        let msk = core::ptr::read_unaligned(pat.as_ptr().add(idx) as *const __m512i);
        let v = _mm512_and_si512(cur, msk);
        core::ptr::write_unaligned(dst.add(w) as *mut __m512i, v);
        let c64 = _mm512_popcnt_epi64(v);
        core::ptr::write_unaligned(cc.as_mut_ptr() as *mut __m512i, c64);
        for k in 0..8 {
            *pref_ptr.add(w + k) = acc;
            *cnt_ptr.add(w + k) = cc[k] as u8;
            acc += cc[k] as u32;
        }
        idx += 64;
        if idx >= per {
            idx -= per;
        }
        w += 8;
    }
    *o = idx;
    *w_out = w;
    *acc_out = acc;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_pat_avx2(
    pat: &[u8],
    per: usize,
    o: &mut usize,
    dst: *mut u64,
    cnt_ptr: *mut u8,
    pref_ptr: *mut u32,
    full_words: usize,
    w_out: &mut usize,
    acc_out: &mut u32,
) {
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0F_i8);
    let zero = _mm256_setzero_si256();
    let mut cc = [0u64; 4];

    let mut w = 0usize;
    let mut acc = 0u32;
    let mut idx = *o;

    while w + 4 <= full_words {
        let cur = core::ptr::read_unaligned(dst.add(w) as *const __m256i);
        let msk = core::ptr::read_unaligned(pat.as_ptr().add(idx) as *const __m256i);
        let v = _mm256_and_si256(cur, msk);
        core::ptr::write_unaligned(dst.add(w) as *mut __m256i, v);

        let lo = _mm256_and_si256(v, low_mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        let c8 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
        let c64 = _mm256_sad_epu8(c8, zero);
        core::ptr::write_unaligned(cc.as_mut_ptr() as *mut __m256i, c64);

        for k in 0..4 {
            *pref_ptr.add(w + k) = acc;
            *cnt_ptr.add(w + k) = cc[k] as u8;
            acc += cc[k] as u32;
        }
        idx += 32;
        if idx >= per {
            idx -= per;
        }
        w += 4;
    }
    *o = idx;
    *w_out = w;
    *acc_out = acc;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prefix_u8_to_u32_avx2(
    cnt: *const u8,
    pref: *mut u32,
    num_words: usize,
    w_io: &mut usize,
    acc_io: &mut u32,
) {
    let mut w = *w_io;
    let mut v_carry = _mm256_set1_epi32(*acc_io as i32);
    let zero = _mm256_setzero_si256();
    while w + 8 <= num_words {
        let b8 = _mm_loadl_epi64(cnt.add(w) as *const __m128i);
        let v = _mm256_cvtepu8_epi32(b8);
        let s1 = _mm256_add_epi32(v, _mm256_slli_si256(v, 4));
        let s2 = _mm256_add_epi32(s1, _mm256_slli_si256(s1, 8));
        let lo_sum = _mm_shuffle_epi32(_mm256_castsi256_si128(s2), 0xFF);
        let inc = _mm256_add_epi32(s2, _mm256_inserti128_si256(zero, lo_sum, 1));
        let exc = _mm256_add_epi32(_mm256_sub_epi32(inc, v), v_carry);
        core::ptr::write_unaligned(pref.add(w) as *mut __m256i, exc);
        let tot = _mm256_add_epi32(inc, v_carry);
        let hi128 = _mm256_extracti128_si256(tot, 1);
        v_carry = _mm256_broadcastd_epi32(_mm_shuffle_epi32(hi128, 0xFF));
        w += 8;
    }
    *acc_io = _mm_cvtsi128_si32(_mm256_castsi256_si128(v_carry)) as u32;
    *w_io = w;
}
