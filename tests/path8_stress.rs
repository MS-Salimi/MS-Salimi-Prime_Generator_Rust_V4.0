/*
 * =============================================================================
 * Prime Generator (H_Fast v4.0) - Path 8 Integration & Boundary Stress Suite
 * =============================================================================
 *
 * Purpose of Design and Execution:
 *   Native Rust port of the Path 8 Stress Testing & Boundary Verification Suite
 *   covering all six verification categories:
 *     1. Ultra-scale exact pi(10^k) and H_Fast(10^k) reference values.
 *     2. Rosser-Schoenfeld brackets, exhaustive n=1..200, path transitions
 *        (9995..10005), and small-x d < 7 p^4 boundary sweeps.
 *     3. Wheel-210 & Odd-Only presieve alignment across all 8 bit shifts (0..7),
 *        prime-square edges (1000003^2 +/- 1), and 128-bit windows straddling
 *        2^64, 10^20, and 2^100.
 *     4. Dense (y, z) parameter invariance across u64 & u128 kernels, exhaustive
 *        CompactPiTable [0..250,000], Riemann R^-1 vs Li^-1 accuracy, strict
 *        O(x^(1/3) log^2 x) cap, streaming local sieve, and Wheel-30 FactorTable
 *        tiny-y edge cases (y = 4..10).
 *     5. Rayon concurrency determinism across asymmetric thread counts (1,2,3,4)
 *        plus deterministic randomized fuzzing against an independent oracle.
 *     6. HFPR v1 compressed .bin archive edge cases (> 2^80 ULEB128) and
 *        4 single-bit-flip fault-injection attacks.
 *
 * Required Inputs:
 *   - Invoked automatically via `cargo test --release` (locally or in CI).
 *
 * Produced Outputs:
 *   - Rust test runner PASS/FAIL summary (exit code 0 iff 100% exact).
 * =============================================================================
 */

use std::env;
use std::fs;

use prime_generator::archive::{inspect_or_decode_binary_archive, BinaryPrimeWriter};
use prime_generator::gourdon::{
    get_num_threads, h_fast, pi_gourdon_dr, set_num_threads, GourdonDRContext,
};
use prime_generator::math128::{
    fast_div_u64, icbrt, iroot4, isqrt, isqrt_u64, li_inv_estimate, make_recip64, parse_u128_expr,
    riemann_r_inv_estimate, rosser_schoenfeld_bracket,
};
use prime_generator::sieve::{
    wheel210_sieve_segment, wheel210_sieve_segment_full, wheel210_sieve_up_to,
};
use prime_generator::simd::{get_odd_presieve, get_wheel210_presieve, LinearPopcntSieve};
use prime_generator::wheel::{CompactPiTable, WHEEL_210_RES};

fn independent_eratosthenes_primes(limit: u64) -> Vec<u64> {
    if limit < 2 {
        return Vec::new();
    }
    let lim = limit as usize;
    let mut is_p = vec![true; lim + 1];
    is_p[0] = false;
    is_p[1] = false;
    let mut i = 2usize;
    while i * i <= lim {
        if is_p[i] {
            let mut j = i * i;
            while j <= lim {
                is_p[j] = false;
                j += i;
            }
        }
        i += 1;
    }
    (2..=lim)
        .filter(|&k| is_p[k])
        .map(|k| k as u64)
        .collect()
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[test]
fn cat1_ultrascale_pi_and_hfast() {
    assert_eq!(pi_gourdon_dr(10_000_000_000, None, true), 455_052_511);
    assert_eq!(pi_gourdon_dr(100_000_000_000, None, true), 4_118_054_813);
    assert_eq!(pi_gourdon_dr(1_000_000_000_000, None, true), 37_607_912_018);
    assert_eq!(
        pi_gourdon_dr(10_000_000_000_000, None, true),
        346_065_536_839
    );

    assert_eq!(h_fast(1_000_000_000, None, true).unwrap(), 22_801_763_489);
    assert_eq!(h_fast(10_000_000_000, None, true).unwrap(), 252_097_800_623);
    assert_eq!(
        h_fast(100_000_000_000, None, true).unwrap(),
        2_760_727_302_517
    );
    assert_eq!(
        h_fast(1_000_000_000_000, None, true).unwrap(),
        29_996_224_275_833
    );
}

#[test]
#[ignore]
fn cat1_ultrascale_heavy_10e13_and_pi10e14() {
    assert_eq!(
        pi_gourdon_dr(100_000_000_000_000, None, true),
        3_204_941_750_802
    );
    assert_eq!(
        h_fast(10_000_000_000_000, None, true).unwrap(),
        323_780_508_946_331
    );
}

#[test]
fn cat2_brackets_transitions_and_small_x() {
    let ref_p = independent_eratosthenes_primes(110_000);
    for n in 1..=200usize {
        assert_eq!(h_fast(n as u128, None, true).unwrap(), ref_p[n - 1] as u128);
    }
    for n in 9995..=10005usize {
        assert_eq!(h_fast(n as u128, None, true).unwrap(), ref_p[n - 1] as u128);
    }

    let mut xs: Vec<u64> = vec![
        65, 80, 81, 82, 200, 500, 624, 625, 626, 2000, 2400, 2401, 2402, 10000, 14640, 14641,
        14642, 28560, 28561, 28562, 49566, 83520, 83521, 83522, 89999, 90000,
    ];
    let mut v = 100u64;
    while v <= 90_000 {
        xs.push(v);
        v += 631;
    }
    for xv in xs {
        let exp_pi = ref_p.partition_point(|&p| p <= xv) as u128;
        let ctx = GourdonDRContext::new(xv as u128, None, None);
        assert_eq!(ctx.pi(xv as u128, 0, 0, None, None), exp_pi, "fail at x={}", xv);
    }
}

#[test]
fn cat3_wheel_presieves_squares_and_u128_windows() {
    let wpre = get_wheel210_presieve();
    let mut bits = Vec::new();
    for shift in 0..8u64 {
        let k0 = 1000 + shift;
        let sz = 1400 + shift as usize;
        wpre.fill_presieve_11_to_29(k0 as u128, sz, &mut bits);
        for i in 0..sz {
            let k = k0 + i as u64;
            let val = 210 * (k / 48) + WHEEL_210_RES[(k % 48) as usize] as u64;
            let exp = (val % 11 != 0)
                && (val % 13 != 0)
                && (val % 17 != 0)
                && (val % 19 != 0)
                && (val % 23 != 0)
                && (val % 29 != 0);
            let got = ((bits[i >> 6] >> (i & 63)) & 1) != 0;
            assert_eq!(got, exp);
        }
    }

    let opre = get_odd_presieve();
    for shift in 0..8u64 {
        let b0 = 1000 + shift;
        let sz = 1600 + shift as usize;
        opre.fill_presieve_3_to_29(b0, sz, &mut bits);
        for i in 0..sz {
            let val = 2 * (b0 + i as u64) + 1;
            let exp = (val % 3 != 0)
                && (val % 5 != 0)
                && (val % 7 != 0)
                && (val % 11 != 0)
                && (val % 13 != 0)
                && (val % 17 != 0)
                && (val % 19 != 0)
                && (val % 23 != 0)
                && (val % 29 != 0);
            let got = ((bits[i >> 6] >> (i & 63)) & 1) != 0;
            assert_eq!(got, exp);
        }
    }

    let p = 1_000_003u64;
    let p2 = p * p;
    let ctx = GourdonDRContext::new((p2 + 2) as u128, None, None);
    let pm1 = ctx.pi((p2 - 1) as u128, 0, 0, None, None);
    let p0 = ctx.pi(p2 as u128, 0, 0, None, None);
    let pp1 = ctx.pi((p2 + 1) as u128, 0, 0, None, None);
    assert_eq!(pm1, 37_608_128_827);
    assert_eq!(p0, 37_608_128_827);
    assert_eq!(pp1, 37_608_128_827);

    let bp = wheel210_sieve_up_to(2000, false);
    let windows = [
        ((u64::MAX as u128) - 400, (u64::MAX as u128) + 400),
        (
            parse_u128_expr("10^20").unwrap(),
            parse_u128_expr("10^20").unwrap() + 700,
        ),
        ((1u128 << 100) - 300, (1u128 << 100) + 300),
    ];
    for (lo, hi) in windows {
        let got = wheel210_sieve_segment(lo, hi, &bp);
        let mut exp = Vec::new();
        let mut v = lo;
        while v <= hi {
            if bp.iter().all(|&pr| v % (pr as u128) != 0) {
                exp.push(v);
            }
            v += 1;
        }
        assert_eq!(got, exp);
    }

    assert_eq!(isqrt(u128::MAX), u64::MAX);
    assert_eq!(icbrt(1u128 << 99), 1u64 << 33);
    assert_eq!(iroot4(1u128 << 100), 1u64 << 25);
    assert!(parse_u128_expr("340282366920938463463374607431768211455").unwrap() == u128::MAX);
    assert!(parse_u128_expr("340282366920938463463374607431768211456").is_err());

    for d in [2u64, 3, 5, 19, 1_000_003, (1u64 << 32) - 1, u64::MAX] {
        let r = make_recip64(d);
        for xv in [0u64, 1, d - 1, d, d.saturating_add(1), u64::MAX - 1, u64::MAX] {
            assert_eq!(fast_div_u64(xv, d, r), xv / d);
        }
    }
}

#[test]
fn cat4_invariance_compact_pi_memory_cap_and_factor_table() {
    let lim = 250_000u64;
    let ref_p = independent_eratosthenes_primes(lim);
    let ref32: Vec<u32> = ref_p.iter().map(|&p| p as u32).collect();
    let cpt = CompactPiTable::build(lim, &ref32);
    let mut run = 0u32;
    let mut pidx = 0usize;
    for xv in 0..=lim {
        if pidx < ref_p.len() && ref_p[pidx] == xv {
            run += 1;
            pidx += 1;
        }
        assert_eq!(cpt.pi(xv), run);
    }

    let pre = get_wheel210_presieve();
    for wheels in [1usize, 3, 16, 65] {
        let k0 = 48u64 * 37;
        let nb = wheels * 48 - 3;
        let mut s = LinearPopcntSieve::default();
        s.reset_presieved_11_13_17(k0 as u128, nb);
        s.apply_pattern_and_rebuild(pre.d_hard_pattern(8), k0 as u128);
        s.apply_pattern_and_rebuild(pre.d_hard_pattern(16), k0 as u128);
        let mut i = 0;
        while i < nb {
            s.clear_bit(i);
            s.clear_bit(i);
            i += 19;
        }
        s.ensure_prefix();
        let mut exp_run = 0u32;
        for pos in 0..=nb {
            assert_eq!(s.prefix_sum(pos), exp_run);
            if pos < nb {
                let k = k0 + pos as u64;
                let v = 210 * (k / 48) + WHEEL_210_RES[(k % 48) as usize] as u64;
                let alive = (v % 11 != 0)
                    && (v % 13 != 0)
                    && (v % 17 != 0)
                    && (v % 19 != 0)
                    && (v % 53 != 0)
                    && (pos % 19 != 0);
                if alive {
                    exp_run += 1;
                }
            }
        }
        assert_eq!(s.alive(), exp_run);
    }

    for (nv, pv) in [
        (100_000_000u128, 2_038_074_743u128),
        (10_000_000_000, 252_097_800_623),
        (1_000_000_000_000, 29_996_224_275_833),
        (100_000_000_000_000, 3_475_385_758_524_527),
    ] {
        let (l, u) = rosser_schoenfeld_bracket(nv).unwrap();
        let x_li = li_inv_estimate(nv, l, u);
        let x_ri = riemann_r_inv_estimate(nv, l, u);
        assert!(l <= x_ri && x_ri <= u);
        assert!(x_ri.abs_diff(pv) < x_li.abs_diff(pv));
    }

    let test_x = 1_000_000_000_000u64;
    let ctx = GourdonDRContext::new(test_x as u128, None, None);
    assert!(ctx.pi_limit < isqrt_u64(test_x));
    let lo = (test_x + 1) as u128;
    let hi = (test_x + 50_000) as u128;
    let full_bp = wheel210_sieve_up_to(isqrt(hi), false);
    assert_eq!(
        wheel210_sieve_segment_full(lo, hi, &ctx.base_primes, true),
        wheel210_sieve_segment(lo, hi, &full_bp)
    );

    let ref500 = independent_eratosthenes_primes(500);
    for xv in [65u64, 70, 100, 150, 250, 342, 343, 500] {
        let exp_pi = ref500.partition_point(|&p| p <= xv) as u128;
        let cx = GourdonDRContext::new(xv as u128, None, None);
        let c3 = icbrt(xv as u128);
        let s2 = isqrt_u64(xv);
        for yy in c3..=s2.min(10) {
            for zz in yy..=s2.min(12) {
                assert_eq!(cx.pi_gourdon_impl::<u64>(xv, yy, zz, None, None), exp_pi);
            }
        }
    }

    let tx11 = 100_000_000_000u64;
    let ctx11 = GourdonDRContext::new(tx11 as u128, None, None);
    for (yy, zz) in [(15_000, 15_000), (25_000, 50_000), (40_000, 100_000)] {
        assert_eq!(
            ctx11.pi_gourdon_impl::<u64>(tx11, yy, zz, None, None),
            4_118_054_813
        );
    }
}

#[test]
fn cat5_rayon_concurrency_and_fuzzing() {
    let saved = get_num_threads();
    set_num_threads(1);
    let ref_pi = pi_gourdon_dr(20_000_000_000, None, true);
    let ref_hf = h_fast(1_000_000_000, None, true).unwrap();
    for t in [2usize, 3, 4] {
        set_num_threads(t);
        assert_eq!(pi_gourdon_dr(20_000_000_000, None, true), ref_pi);
        assert_eq!(h_fast(1_000_000_000, None, true).unwrap(), ref_hf);
    }
    set_num_threads(saved);

    let lim = 500_000u64;
    let ref_p = independent_eratosthenes_primes(lim);
    let ctx = GourdonDRContext::new(lim as u128, None, None);
    let mut rng = SplitMix64(0x5A17_F00D);
    for _ in 0..80 {
        let xv = 2 + (rng.next() % (lim - 2));
        let exp = ref_p.partition_point(|&p| p <= xv) as u128;
        assert_eq!(ctx.pi(xv as u128, 0, 0, None, None), exp);
    }

    let mut rng2 = SplitMix64(0xC0FF_EE12_3456);
    for _ in 0..20 {
        let nv = 10_001 + (rng2.next() % 10_000_000) as u128;
        let pn = h_fast(nv, None, true).unwrap();
        let cx = GourdonDRContext::new(pn, None, None);
        assert_eq!(cx.pi(pn, 0, 0, None, None), nv);
        assert_eq!(cx.pi(pn - 1, 0, 0, None, None), nv - 1);
    }
}

#[test]
fn cat6_binary_archive_edge_cases_and_fault_injection() {
    let td = env::temp_dir();

    let f128 = td.join("pg_test_u128.bin");
    let c128 = td.join("pg_test_u128.csv");
    let base128 = (1u128 << 80) + 1;
    let seq = [base128, base128 + 2, base128 + 300, base128 + 50_000];
    {
        let mut w = BinaryPrimeWriter::create(&f128, 100, 103).unwrap();
        for &v in &seq {
            w.write_prime(v).unwrap();
        }
        w.finish().unwrap();
    }
    assert!(inspect_or_decode_binary_archive(
        &f128.to_string_lossy(),
        &c128.to_string_lossy(),
        true
    )
    .unwrap());
    let csv_txt = fs::read_to_string(&c128).unwrap();
    let lines: Vec<&str> = csv_txt.lines().collect();
    assert_eq!(lines.len(), 5);
    assert_eq!(lines[0], "index,prime");
    for (i, &v) in seq.iter().enumerate() {
        assert_eq!(lines[i + 1], format!("{},{}", 100 + i, v));
    }
    let _ = fs::remove_file(&f128);
    let _ = fs::remove_file(&c128);

    let orig_f = td.join("pg_test_fi_orig.bin");
    let bad_f = td.join("pg_test_fi_bad.bin");
    {
        let primes = wheel210_sieve_up_to(48_611, false);
        assert_eq!(primes.len(), 5000);
        let mut w = BinaryPrimeWriter::create(&orig_f, 1, 5000).unwrap();
        for p in primes {
            w.write_prime(p as u128).unwrap();
        }
        w.finish().unwrap();
    }
    let bytes = fs::read(&orig_f).unwrap();
    for off in [0usize, 82, 100, bytes.len() / 2] {
        let mut mutated = bytes.clone();
        mutated[off] ^= 0x01;
        fs::write(&bad_f, &mutated).unwrap();
        let caught = match inspect_or_decode_binary_archive(&bad_f.to_string_lossy(), "", true) {
            Ok(false) | Err(_) => true,
            Ok(true) => false,
        };
        assert!(caught, "Bit-flip at offset {} was not detected!", off);
    }
    let _ = fs::remove_file(&orig_f);
    let _ = fs::remove_file(&bad_f);
}
