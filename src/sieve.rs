/*
 * =============================================================================
 * Prime Generator (H_Fast v4.0) - Rayon-Parallel Wheel-210 Segmented Sieves
 * =============================================================================
 *
 * Purpose of Design and Execution:
 *   Implements presieved, SIMD-accelerated 128-bit Wheel-210 segmented sieves
 *   with Rayon parallelism:
 *     - wheel210_fill_segment: Native u64 fast path + exact u128 path.
 *     - wheel210_sieve_segment: Extracts surviving primes in [low, high].
 *     - wheel210_sieve_segment_full: True O(x^(1/3)) RAM streaming local sieve
 *       that streams sieving primes in (max_small, sqrt(high)] via Rayon chunks.
 *     - wheel210_sieve_up_to: Parallel 32-bit base-prime generator.
 *     - wheel210_segmented_nth_prime: Fast direct sieve for small n <= 10,000.
 *
 * Required Inputs:
 *   - Interval bounds [low, high], base prime slice, or index n >= 1.
 *
 * Produced Outputs:
 *   - Exact sorted prime vectors (Vec<u32> or Vec<u128>) or exact p_n.
 * =============================================================================
 */

use rayon::prelude::*;

use crate::math128::{bit_length_u64, isqrt, isqrt_u64, rosser_schoenfeld_bracket};
use crate::simd::{count_bits_range, get_wheel210_presieve, Wheel210Presieve};
use crate::wheel::{
    get_cache_config, phi4, phi4_u64, PHI4_TAB, WHEEL_210_GAP, WHEEL_210_OFFSET, WHEEL_210_RES,
    WHEEL_BASE_IDX, WHEEL_STEP_ADD,
};

#[derive(Clone, Copy)]
pub struct WheelPrimeState {
    pub q48: u64,
    pub next_off: u128,
    pub a: u8,
    pub t: u8,
}

pub fn wheel210_fill_segment(
    start_val: u128,
    high: u128,
    k_start: u128,
    size: usize,
    base_primes: &[u32],
    bits: &mut Vec<u64>,
) {
    if size == 0 {
        bits.clear();
        return;
    }

    let pre = get_wheel210_presieve();
    pre.fill_presieve_11_to_29(k_start, size, bits);
    Wheel210Presieve::restore_small_presieved_primes(start_val, high, k_start, bits);

    let limit_p = isqrt(high);

    if high <= u64::MAX as u128 {
        let sv64 = start_val as u64;
        let hi64 = high as u64;
        let kstart64 = k_start as u64;
        let sv_m1 = sv64 - 1;

        for &p32 in base_primes {
            let p = p32 as u64;
            if p <= Wheel210Presieve::FULL_PRESIEVE_MAX_P {
                continue;
            }
            if p > limit_p {
                break;
            }

            let mut q_min = sv_m1 / p + 1;
            if q_min < p {
                q_min = p;
            }
            if (q_min as u128) * (p as u128) > (hi64 as u128) {
                continue;
            }

            let j_lo = phi4_u64(q_min - 1);
            let q_q = j_lo / 48;
            let mut t = (j_lo % 48) as usize;

            let q_p = p / 210;
            let a = (PHI4_TAB[(p - q_p * 210) as usize] - 1) as usize;

            let k_first =
                48 * (p * q_q + q_p * (WHEEL_210_RES[t] as u64)) + (WHEEL_BASE_IDX[a][t] as u64);
            if k_first < kstart64 || (k_first - kstart64) >= (size as u64) {
                continue;
            }

            let mut idx = (k_first - kstart64) as usize;
            let step_add = &WHEEL_STEP_ADD[a];

            if q_p == 0 {
                while idx < size {
                    bits[idx >> 6] &= !(1u64 << (idx & 63));
                    idx += step_add[t] as usize;
                    t += 1;
                    if t == 48 {
                        t = 0;
                    }
                }
            } else {
                let q48 = 48 * q_p;
                loop {
                    bits[idx >> 6] &= !(1u64 << (idx & 63));
                    let delta = (q48 * (WHEEL_210_GAP[t] as u64) + (step_add[t] as u64)) as usize;
                    if delta >= size - idx {
                        break;
                    }
                    idx += delta;
                    t += 1;
                    if t == 48 {
                        t = 0;
                    }
                }
            }
        }
        return;
    }

    for &p32 in base_primes {
        let p = p32 as u64;
        if p <= Wheel210Presieve::FULL_PRESIEVE_MAX_P {
            continue;
        }
        if p > limit_p {
            break;
        }
        let p128 = p as u128;

        let mut q_min = (start_val - 1) / p128 + 1;
        if q_min < p128 {
            q_min = p128;
        }
        if q_min > high / p128 {
            continue;
        }

        let j_lo = phi4(q_min - 1);
        let q_q = j_lo / 48;
        let mut t = (j_lo % 48) as usize;

        let q_p = p / 210;
        let a = (PHI4_TAB[(p - q_p * 210) as usize] - 1) as usize;

        let k_first = 48u128 * (p128 * q_q + (q_p as u128) * (WHEEL_210_RES[t] as u128))
            + (WHEEL_BASE_IDX[a][t] as u128);
        if k_first < k_start || (k_first - k_start) >= (size as u128) {
            continue;
        }

        let mut idx = (k_first - k_start) as usize;
        let step_add = &WHEEL_STEP_ADD[a];

        if q_p == 0 {
            while idx < size {
                bits[idx >> 6] &= !(1u64 << (idx & 63));
                idx += step_add[t] as usize;
                t += 1;
                if t == 48 {
                    t = 0;
                }
            }
        } else {
            let q48 = 48 * q_p;
            loop {
                bits[idx >> 6] &= !(1u64 << (idx & 63));
                let delta = (q48 * (WHEEL_210_GAP[t] as u64) + (step_add[t] as u64)) as usize;
                if delta >= size - idx {
                    break;
                }
                idx += delta;
                t += 1;
                if t == 48 {
                    t = 0;
                }
            }
        }
    }
}

pub fn wheel210_sieve_segment(low: u128, high: u128, base_primes: &[u32]) -> Vec<u128> {
    let mut primes = Vec::new();
    if high < 2 || low > high {
        return primes;
    }
    for sp in [2u128, 3, 5, 7] {
        if low <= sp && sp <= high {
            primes.push(sp);
        }
    }

    let start_val = low.max(11);
    if start_val > high {
        return primes;
    }

    let k_start = phi4(start_val - 1);
    let k_end_excl = phi4(high);
    if k_start >= k_end_excl {
        return primes;
    }

    let size = (k_end_excl - k_start) as usize;
    let mut seg_bits = Vec::new();
    wheel210_fill_segment(start_val, high, k_start, size, base_primes, &mut seg_bits);

    let q_word = k_start / 48;
    let mut r_word = (k_start % 48) as usize;
    let mut base_word = q_word * 210;

    for &orig_word in &seg_bits {
        let mut word = orig_word;
        while word != 0 {
            let bit_pos = word.trailing_zeros() as usize;
            primes.push(base_word + (WHEEL_210_OFFSET[r_word + bit_pos] as u128));
            word &= word - 1;
        }
        r_word += 16;
        base_word += 210;
        if r_word >= 48 {
            r_word -= 48;
            base_word += 210;
        }
    }
    primes
}

pub fn wheel210_sieve_segment_full(
    low: u128,
    high: u128,
    small_primes: &[u32],
    parallel: bool,
) -> Vec<u128> {
    if high < 2 || low > high {
        return Vec::new();
    }
    let limit_p = isqrt(high);
    if let Some(&last_p) = small_primes.last() {
        if (last_p as u64) >= limit_p {
            return wheel210_sieve_segment(low, high, small_primes);
        }
    }

    let mut primes = Vec::new();
    for sp in [2u128, 3, 5, 7] {
        if low <= sp && sp <= high {
            primes.push(sp);
        }
    }

    let start_val = low.max(11);
    if start_val > high {
        return primes;
    }

    let k_start = phi4(start_val - 1);
    let k_end_excl = phi4(high);
    if k_start >= k_end_excl {
        return primes;
    }

    let size = (k_end_excl - k_start) as usize;
    let mut seg_bits = Vec::new();
    wheel210_fill_segment(start_val, high, k_start, size, small_primes, &mut seg_bits);

    let max_small = small_primes.last().copied().map(|v| v as u64).unwrap_or(10);
    if limit_p > max_small {
        let p_start = (max_small + 1).max(11);
        let chunk_span = get_cache_config().sieve_span.max(1_048_576);
        let n_ch = ((limit_p - p_start) / chunk_span + 1) as usize;

        let root_lim_p = isqrt_u64(limit_p);
        let local_root_primes: Vec<u32>;
        let root_p_slice: &[u32] = if max_small < root_lim_p {
            local_root_primes = wheel210_sieve_up_to(root_lim_p, false);
            &local_root_primes
        } else {
            small_primes
        };

        let is_u64_fast = high <= u64::MAX as u128;
        let sv64 = start_val as u64;
        let hi64 = high as u64;
        let kstart64 = k_start as u64;
        let sv_m1 = sv64.wrapping_sub(1);

        let process_chunk = |ch: usize| -> Vec<u32> {
            let p_lo = p_start + (ch as u64) * chunk_span;
            let p_hi = limit_p.min(p_lo + chunk_span - 1);
            if p_lo > p_hi {
                return Vec::new();
            }
            let pk_s = phi4_u64(p_lo - 1);
            let pk_e = phi4_u64(p_hi);
            if pk_s >= pk_e {
                return Vec::new();
            }
            let p_sz = (pk_e - pk_s) as usize;

            let mut p_bits = Vec::new();
            wheel210_fill_segment(
                p_lo as u128,
                p_hi as u128,
                pk_s as u128,
                p_sz,
                root_p_slice,
                &mut p_bits,
            );

            let mut hits = Vec::new();
            let q_word = pk_s / 48;
            let mut r_word = (pk_s % 48) as usize;
            let mut base_word = q_word * 210;

            for &orig_w in &p_bits {
                let mut word = orig_w;
                while word != 0 {
                    let bit_pos = word.trailing_zeros() as usize;
                    let p = base_word + (WHEEL_210_OFFSET[r_word + bit_pos] as u64);
                    word &= word - 1;

                    if is_u64_fast {
                        let mut q_min = sv_m1 / p + 1;
                        if q_min < p {
                            q_min = p;
                        }
                        if (q_min as u128) * (p as u128) > (hi64 as u128) {
                            continue;
                        }
                        let j_lo = phi4_u64(q_min - 1);
                        let q_q = j_lo / 48;
                        let mut t = (j_lo % 48) as usize;
                        let q_p = p / 210;
                        let a = (PHI4_TAB[(p - q_p * 210) as usize] - 1) as usize;
                        let k_f = 48 * (p * q_q + q_p * (WHEEL_210_RES[t] as u64))
                            + (WHEEL_BASE_IDX[a][t] as u64);
                        if k_f < kstart64 || (k_f - kstart64) >= (size as u64) {
                            continue;
                        }

                        let mut idx = (k_f - kstart64) as usize;
                        let step_add = &WHEEL_STEP_ADD[a];
                        let q48 = 48 * q_p;
                        loop {
                            hits.push(idx as u32);
                            let delta =
                                (q48 * (WHEEL_210_GAP[t] as u64) + (step_add[t] as u64)) as usize;
                            if delta >= size - idx {
                                break;
                            }
                            idx += delta;
                            t += 1;
                            if t == 48 {
                                t = 0;
                            }
                        }
                    } else {
                        let p128 = p as u128;
                        let mut q_min = (start_val - 1) / p128 + 1;
                        if q_min < p128 {
                            q_min = p128;
                        }
                        if q_min > high / p128 {
                            continue;
                        }
                        let j_lo = phi4(q_min - 1);
                        let q_q = j_lo / 48;
                        let mut t = (j_lo % 48) as usize;
                        let q_p = p / 210;
                        let a = (PHI4_TAB[(p - q_p * 210) as usize] - 1) as usize;
                        let k_f = 48u128
                            * (p128 * q_q + (q_p as u128) * (WHEEL_210_RES[t] as u128))
                            + (WHEEL_BASE_IDX[a][t] as u128);
                        if k_f < k_start || (k_f - k_start) >= (size as u128) {
                            continue;
                        }

                        let mut idx = (k_f - k_start) as usize;
                        let step_add = &WHEEL_STEP_ADD[a];
                        let q48 = 48 * q_p;
                        loop {
                            hits.push(idx as u32);
                            let delta =
                                (q48 * (WHEEL_210_GAP[t] as u64) + (step_add[t] as u64)) as usize;
                            if delta >= size - idx {
                                break;
                            }
                            idx += delta;
                            t += 1;
                            if t == 48 {
                                t = 0;
                            }
                        }
                    }
                }
                r_word += 16;
                base_word += 210;
                if r_word >= 48 {
                    r_word -= 48;
                    base_word += 210;
                }
            }
            hits
        };

        let all_hits: Vec<Vec<u32>> = if parallel && n_ch >= 2 {
            (0..n_ch).into_par_iter().map(process_chunk).collect()
        } else {
            (0..n_ch).map(process_chunk).collect()
        };

        for hits in all_hits {
            for idx in hits {
                let u = idx as usize;
                seg_bits[u >> 6] &= !(1u64 << (u & 63));
            }
        }
    }

    let q_word = k_start / 48;
    let mut r_word = (k_start % 48) as usize;
    let mut base_word = q_word * 210;

    for &orig_word in &seg_bits {
        let mut word = orig_word;
        while word != 0 {
            let bit_pos = word.trailing_zeros() as usize;
            primes.push(base_word + (WHEEL_210_OFFSET[r_word + bit_pos] as u128));
            word &= word - 1;
        }
        r_word += 16;
        base_word += 210;
        if r_word >= 48 {
            r_word -= 48;
            base_word += 210;
        }
    }
    primes
}

pub fn wheel210_sieve_up_to(limit: u64, parallel: bool) -> Vec<u32> {
    assert!(
        limit <= u32::MAX as u64,
        "Base prime sieve limit exceeds 32-bit storage cap (2^32 - 1)."
    );
    if limit < 2 {
        return Vec::new();
    }
    if limit <= 10 {
        return [2u32, 3, 5, 7]
            .into_iter()
            .filter(|&p| (p as u64) <= limit)
            .collect();
    }

    let root_lim = isqrt_u64(limit);
    let small_primes = wheel210_sieve_up_to(root_lim, false);
    let cache = get_cache_config();
    let pre = get_wheel210_presieve();
    let seg_span = cache.sieve_span;

    let total_span = limit - 10;
    let num_segs = ((total_span + seg_span - 1) / seg_span) as usize;
    let nthreads = rayon::current_num_threads();

    if parallel && nthreads > 1 && num_segs >= 6 {
        let num_chunks = num_segs.min(nthreads * 2);
        let chunk_primes: Vec<Vec<u32>> = (0..num_chunks)
            .into_par_iter()
            .map(|ch| {
                let s_lo = (ch * num_segs) / num_chunks;
                let s_hi = ((ch + 1) * num_segs) / num_chunks;
                let ch_low = 11 + (s_lo as u64) * seg_span;
                let ch_high = limit.min(11 + (s_hi as u64) * seg_span - 1);
                if ch_low > ch_high {
                    return Vec::new();
                }

                let k_ch_0 = phi4_u64(ch_low - 1);
                let ch_root = isqrt_u64(ch_high);

                let mut states = Vec::with_capacity(small_primes.len());
                for &p32 in &small_primes {
                    let p = p32 as u64;
                    if p <= Wheel210Presieve::FULL_PRESIEVE_MAX_P {
                        continue;
                    }
                    if p > ch_root {
                        break;
                    }
                    let mut q_min = (ch_low - 1) / p + 1;
                    if q_min < p {
                        q_min = p;
                    }
                    if q_min > ch_high / p {
                        continue;
                    }
                    let j_lo = phi4_u64(q_min - 1);
                    let q_q = j_lo / 48;
                    let t = (j_lo % 48) as u8;
                    let q_p = p / 210;
                    let a_p = (PHI4_TAB[(p - q_p * 210) as usize] - 1) as u8;
                    let k_first = 48 * (p * q_q + q_p * (WHEEL_210_RES[t as usize] as u64))
                        + (WHEEL_BASE_IDX[a_p as usize][t as usize] as u64);
                    states.push(WheelPrimeState {
                        q48: 48 * q_p,
                        next_off: (k_first - k_ch_0) as u128,
                        a: a_p,
                        t,
                    });
                }

                let mut out = Vec::new();
                let mut seg_bits = Vec::new();
                let mut low = ch_low;
                while low <= ch_high {
                    let high = if ch_high - low < seg_span {
                        ch_high
                    } else {
                        low + seg_span - 1
                    };
                    let k_start = phi4_u64(low - 1);
                    let k_end_excl = phi4_u64(high);
                    if k_start < k_end_excl {
                        let size = (k_end_excl - k_start) as usize;
                        pre.fill_presieve_11_to_29(k_start as u128, size, &mut seg_bits);
                        Wheel210Presieve::restore_small_presieved_primes(
                            low as u128,
                            high as u128,
                            k_start as u128,
                            &mut seg_bits,
                        );

                        for st in &mut states {
                            if st.next_off >= (size as u128) {
                                st.next_off -= size as u128;
                                continue;
                            }
                            let mut idx = st.next_off as usize;
                            let mut t = st.t as usize;
                            let step_add = &WHEEL_STEP_ADD[st.a as usize];
                            if st.q48 == 0 {
                                while idx < size {
                                    seg_bits[idx >> 6] &= !(1u64 << (idx & 63));
                                    idx += step_add[t] as usize;
                                    t += 1;
                                    if t == 48 {
                                        t = 0;
                                    }
                                }
                            } else {
                                let q48 = st.q48;
                                while idx < size {
                                    seg_bits[idx >> 6] &= !(1u64 << (idx & 63));
                                    idx += (q48 * (WHEEL_210_GAP[t] as u64)
                                        + (step_add[t] as u64))
                                        as usize;
                                    t += 1;
                                    if t == 48 {
                                        t = 0;
                                    }
                                }
                            }
                            st.next_off = (idx - size) as u128;
                            st.t = t as u8;
                        }

                        let q_word = k_start / 48;
                        let mut r_word = (k_start % 48) as usize;
                        let mut base_word = q_word * 210;
                        for &orig_w in &seg_bits {
                            let mut word = orig_w;
                            while word != 0 {
                                let bit_pos = word.trailing_zeros() as usize;
                                out.push(
                                    (base_word + (WHEEL_210_OFFSET[r_word + bit_pos] as u64))
                                        as u32,
                                );
                                word &= word - 1;
                            }
                            r_word += 16;
                            base_word += 210;
                            if r_word >= 48 {
                                r_word -= 48;
                                base_word += 210;
                            }
                        }
                    }
                    if high == ch_high {
                        break;
                    }
                    low = high + 1;
                }
                out
            })
            .collect();

        let total_sz: usize = 4 + chunk_primes.iter().map(Vec::len).sum::<usize>();
        let mut primes = Vec::with_capacity(total_sz);
        primes.extend_from_slice(&[2, 3, 5, 7]);
        for v in chunk_primes {
            primes.extend_from_slice(&v);
        }
        return primes;
    }

    let est_cap = (limit / ((bit_length_u64(limit) / 2).max(2) as u64) + 64) as usize;
    let mut primes = Vec::with_capacity(est_cap);
    for sp in [2u32, 3, 5, 7] {
        if (sp as u64) <= limit {
            primes.push(sp);
        }
    }

    let k_start_0 = phi4_u64(10);
    let mut states = Vec::with_capacity(small_primes.len());
    for &p32 in &small_primes {
        let p = p32 as u64;
        if p <= Wheel210Presieve::FULL_PRESIEVE_MAX_P {
            continue;
        }
        let j_lo = phi4_u64(p - 1);
        let q_q = j_lo / 48;
        let t = (j_lo % 48) as u8;
        let q_p = p / 210;
        let a_p = (PHI4_TAB[(p - q_p * 210) as usize] - 1) as u8;
        let k_first = 48 * (p * q_q + q_p * (WHEEL_210_RES[t as usize] as u64))
            + (WHEEL_BASE_IDX[a_p as usize][t as usize] as u64);
        states.push(WheelPrimeState {
            q48: 48 * q_p,
            next_off: (k_first - k_start_0) as u128,
            a: a_p,
            t,
        });
    }

    let mut seg_bits = Vec::new();
    let mut low = 11u64;
    while low <= limit {
        let high = if limit - low < seg_span {
            limit
        } else {
            low + seg_span - 1
        };
        let k_start = phi4_u64(low - 1);
        let k_end_excl = phi4_u64(high);
        if k_start < k_end_excl {
            let size = (k_end_excl - k_start) as usize;
            pre.fill_presieve_11_to_29(k_start as u128, size, &mut seg_bits);
            Wheel210Presieve::restore_small_presieved_primes(
                low as u128,
                high as u128,
                k_start as u128,
                &mut seg_bits,
            );

            for st in &mut states {
                if st.next_off >= (size as u128) {
                    st.next_off -= size as u128;
                    continue;
                }
                let mut idx = st.next_off as usize;
                let mut t = st.t as usize;
                let step_add = &WHEEL_STEP_ADD[st.a as usize];
                if st.q48 == 0 {
                    while idx < size {
                        seg_bits[idx >> 6] &= !(1u64 << (idx & 63));
                        idx += step_add[t] as usize;
                        t += 1;
                        if t == 48 {
                            t = 0;
                        }
                    }
                } else {
                    let q48 = st.q48;
                    while idx < size {
                        seg_bits[idx >> 6] &= !(1u64 << (idx & 63));
                        idx += (q48 * (WHEEL_210_GAP[t] as u64) + (step_add[t] as u64)) as usize;
                        t += 1;
                        if t == 48 {
                            t = 0;
                        }
                    }
                }
                st.next_off = (idx - size) as u128;
                st.t = t as u8;
            }

            let q_word = k_start / 48;
            let mut r_word = (k_start % 48) as usize;
            let mut base_word = q_word * 210;
            for &orig_w in &seg_bits {
                let mut word = orig_w;
                while word != 0 {
                    let bit_pos = word.trailing_zeros() as usize;
                    primes.push((base_word + (WHEEL_210_OFFSET[r_word + bit_pos] as u64)) as u32);
                    word &= word - 1;
                }
                r_word += 16;
                base_word += 210;
                if r_word >= 48 {
                    r_word -= 48;
                    base_word += 210;
                }
            }
        }
        if high == limit {
            break;
        }
        low = high + 1;
    }
    primes
}

pub fn wheel210_segmented_nth_prime(n: u128) -> Result<u128, String> {
    const SMALL: [u128; 5] = [2, 3, 5, 7, 11];
    if n <= 5 {
        return Ok(SMALL[(n - 1) as usize]);
    }
    let (_, upper) = rosser_schoenfeld_bracket(n)?;
    let base_primes = wheel210_sieve_up_to(isqrt(upper), false);
    let blk_size = get_cache_config().sieve_span.max(isqrt(upper)) as u128;

    let mut cnt = 4u128;
    let mut low = 11u128;
    let mut seg_bits = Vec::new();

    while low <= upper {
        let high = if upper - low < blk_size {
            upper
        } else {
            low + blk_size - 1
        };
        let k_start = phi4(low - 1);
        let k_end_excl = phi4(high);
        let size = (k_end_excl - k_start) as usize;

        if size > 0 {
            wheel210_fill_segment(low, high, k_start, size, &base_primes, &mut seg_bits);
            let seg_cnt = count_bits_range(&seg_bits, 0, size) as u128;
            if cnt + seg_cnt >= n {
                let mut rem_target = (n - cnt) as u64;
                let q_word = k_start / 48;
                let mut r_word = (k_start % 48) as usize;
                let mut base_word = q_word * 210;

                for &orig_w in &seg_bits {
                    let mut word = orig_w;
                    let pc = word.count_ones() as u64;
                    if rem_target > pc {
                        rem_target -= pc;
                    } else {
                        while rem_target > 1 {
                            word &= word - 1;
                            rem_target -= 1;
                        }
                        return Ok(
                            base_word + (WHEEL_210_OFFSET[r_word + word.trailing_zeros() as usize] as u128)
                        );
                    }
                    r_word += 16;
                    base_word += 210;
                    if r_word >= 48 {
                        r_word -= 48;
                        base_word += 210;
                    }
                }
            }
            cnt += seg_cnt;
        }
        if high == upper {
            break;
        }
        low = high + 1;
    }
    Err("Upper bound exceeded in wheel210_segmented_nth_prime.".to_string())
}
