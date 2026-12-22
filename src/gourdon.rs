/*
 * =============================================================================
 * Prime Generator (H_Fast v4.0) - O(x^(1/3) log^2 x) Gourdon/DR & H_Fast Engine
 * =============================================================================
 *
 * Purpose of Design and Execution:
 *   Implements the complete v4.0 exact, unconditional, pure-integer 128-bit
 *   Gourdon / Deleglise-Rivat prime counting engine and hybrid prime finder
 *   H_Fast(n) with Rayon work-stealing multithreading and O(x^(1/3) log^2 x)
 *   table memory:
 *     - Stage 1: Parallel Wheel-30 FactorTable (0.533 * z bytes — 5.625x RAM cut).
 *     - Stage 2: Parallel Ordinary Leaves Phi_0 via Wheel-30 divisor expansion.
 *     - Stage 3: Parallel S1 + C2_low (L2 CompactPiTable) + Division-Free Odd-Only
 *       L1d C2_high (12 KB L1d bitset + prefix, zero /210 in hot loop).
 *     - Stage 4: Parallel Tiny Special Leaves D_tiny (b <= 7 via FlatPhiTable).
 *     - Stage 5: 8-Tier lpf-Partitioned SfScan + Parallel Composite Leaves C1.
 *     - Stage 6: 8-Tier Pre-Filtered, Front-Loaded Convex Parallel D_hard.
 *     - Stage 7: Dual-Interval Bucket-Sieved Parallel P2 (zero sqrt(x) array).
 *     - H_Fast(n): Pure-integer Riemann R^{-1}(n) estimator + unconditional
 *       Rosser-Schoenfeld safety loop + parallel streaming Wheel-210 local sieve.
 *
 * Required Inputs:
 *   - Upper bound x >= 0 for pi_gourdon_dr(x) or prime index n >= 1 for h_fast(n).
 *
 * Produced Outputs:
 *   - Exact u128 prime count pi(x) or exact u128 n-th prime p_n, plus optional
 *     StageTimings breakdown and thread-safe stderr progress reporting.
 * =============================================================================
 */

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use rayon::prelude::*;

use crate::math128::{
    bit_length, fast_div_u64, icbrt, iroot4, isqrt, isqrt_u64, ln_fixed, make_recip64,
    mul_div_u128, riemann_r_inv_estimate, rosser_schoenfeld_bracket, FP_SCALE_U64,
};
use crate::sieve::{
    wheel210_segmented_nth_prime, wheel210_sieve_segment, wheel210_sieve_segment_full,
    wheel210_sieve_up_to, WheelPrimeState,
};
use crate::simd::{
    build_word_prefix_simd, count_bits_range, get_odd_presieve, get_wheel210_presieve,
    mask_low_bits, LinearPopcntSieve, OddPresieve, Wheel210Presieve,
};
use crate::wheel::{
    get_cache_config, get_flat_phi, phi4, phi4_u64, w30_count, w30_val, CompactPiTable,
    FlatPhiTable, PHI4_TAB, W30_BASE_IDX, W30_GAP, W30_RES, W30_RES_IDX, W30_STEP_ADD,
    WHEEL_210_GAP, WHEEL_210_RES, WHEEL_BASE_IDX, WHEEL_STEP_ADD,
};

static ACTIVE_THREADS: AtomicUsize = AtomicUsize::new(0);
static PROGRESS_MODE: AtomicU8 = AtomicU8::new(0);
static SHOW_BREAKDOWN: AtomicBool = AtomicBool::new(false);

pub fn hw_thread_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

pub fn get_num_threads() -> usize {
    let cur = ACTIVE_THREADS.load(Ordering::Relaxed);
    if cur == 0 {
        let hw = hw_thread_count();
        ACTIVE_THREADS.store(hw, Ordering::Relaxed);
        hw
    } else {
        cur
    }
}

pub fn set_num_threads(t: usize) {
    let clamped = t.clamp(1, 1024);
    ACTIVE_THREADS.store(clamped, Ordering::Relaxed);
}

pub fn run_in_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let t = get_num_threads();
    if t <= 1 || t == rayon::current_num_threads() {
        return f();
    }
    match rayon::ThreadPoolBuilder::new().num_threads(t).build() {
        Ok(pool) => pool.install(f),
        Err(_) => f(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgressMode {
    Auto,
    Always,
    Never,
}

impl ProgressMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ProgressMode::Auto => "Auto (large runs)",
            ProgressMode::Always => "Always ON",
            ProgressMode::Never => "OFF",
        }
    }
}

pub fn get_progress_mode() -> ProgressMode {
    match PROGRESS_MODE.load(Ordering::Relaxed) {
        1 => ProgressMode::Always,
        2 => ProgressMode::Never,
        _ => ProgressMode::Auto,
    }
}

pub fn set_progress_mode(mode: ProgressMode) {
    let code = match mode {
        ProgressMode::Auto => 0,
        ProgressMode::Always => 1,
        ProgressMode::Never => 2,
    };
    PROGRESS_MODE.store(code, Ordering::Relaxed);
}

pub fn get_show_breakdown() -> bool {
    SHOW_BREAKDOWN.load(Ordering::Relaxed)
}

pub fn set_show_breakdown(val: bool) {
    SHOW_BREAKDOWN.store(val, Ordering::Relaxed);
}

pub fn should_enable_progress(large_scale: bool, quiet: bool) -> bool {
    if quiet {
        return false;
    }
    match get_progress_mode() {
        ProgressMode::Never => false,
        ProgressMode::Always => true,
        ProgressMode::Auto => large_scale,
    }
}

#[derive(Clone, Default)]
pub struct StageTimings {
    pub init_ms: f64,
    pub mu_ms: f64,
    pub phi0_ms: f64,
    pub c2_ms: f64,
    pub dtiny_ms: f64,
    pub c1_ms: f64,
    pub dhard_ms: f64,
    pub p2_ms: f64,
    pub local_ms: f64,
    pub total_ms: f64,
    pub y_used: u64,
    pub z_used: u64,
    pub pi_calls: u32,
    pub pi_table_bytes: usize,
    pub base_primes_bytes: usize,
    pub factor_table_bytes: usize,
}

pub fn print_stage_breakdown(st: &StageTimings) {
    let tot = if st.total_ms > 0.0 { st.total_ms } else { 1e-9 };
    let row = |name: &str, ms: f64| {
        println!(
            "    {:<22}{:>9.3} ms  ({:>5.1}%)",
            name,
            ms,
            ms * 100.0 / tot
        );
    };
    println!(
        "  Stage Timing Breakdown (y={}, z={}, pi_calls={}):",
        st.y_used, st.z_used, st.pi_calls
    );
    row("Base Sieve + pi_tab", st.init_ms);
    row("Wheel-30 FactorTab", st.mu_ms);
    row("Ordinary Leaves Phi0", st.phi0_ms);
    row("Single-Prime C2+S1", st.c2_ms);
    row("Tiny Leaves D_tiny", st.dtiny_ms);
    row("Composite Leaves C1", st.c1_ms);
    row("Hard Leaves D_hard", st.dhard_ms);
    row("P2 Wheel-210 Sweep", st.p2_ms);
    if st.local_ms > 0.0 {
        row("Local Wheel-210", st.local_ms);
    }
    row("Total Wall Time", st.total_ms);
    if st.pi_table_bytes > 0 {
        println!(
            "  Compact Tables: CompactPiTable = {:.2} MB | base_primes (u32) = {:.2} MB | W30 FactorTab = {:.2} MB",
            (st.pi_table_bytes as f64) / 1_048_576.0,
            (st.base_primes_bytes as f64) / 1_048_576.0,
            (st.factor_table_bytes as f64) / 1_048_576.0,
        );
    }
}

struct ProgressState {
    printed_any: bool,
    finished: bool,
    last_print: Instant,
}

pub struct ProgressReporter {
    enabled: bool,
    title: String,
    start_tp: Instant,
    state: Mutex<ProgressState>,
}

impl ProgressReporter {
    pub fn new(enabled: bool, title: &str) -> Self {
        let now = Instant::now();
        Self {
            enabled,
            title: title.to_string(),
            start_tp: now,
            state: Mutex::new(ProgressState {
                printed_any: false,
                finished: false,
                last_print: now,
            }),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn update(&self, fraction: f64, stage_label: &str, force: bool) {
        if !self.enabled {
            return;
        }
        let now = Instant::now();
        let mut st = match self.state.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        if st.finished {
            return;
        }
        let since_ms = now.duration_since(st.last_print).as_secs_f64() * 1000.0;
        if !force && since_ms < 50.0 {
            return;
        }
        st.last_print = now;
        let clamped = fraction.clamp(0.0, 1.0);
        let elapsed_s = now.duration_since(self.start_tp).as_secs_f64();

        const BAR_W: usize = 24;
        let filled = ((clamped * BAR_W as f64) + 0.5) as usize;
        let mut bar = String::with_capacity(BAR_W);
        for i in 0..BAR_W {
            if i < filled {
                bar.push('=');
            } else if i == filled && filled < BAR_W {
                bar.push('>');
            } else {
                bar.push(' ');
            }
        }
        let eta_str = if (0.03..0.999).contains(&clamped) {
            format!(" (ETA {:.2}s)", elapsed_s * (1.0 - clamped) / clamped)
        } else {
            String::new()
        };

        let mut stderr = std::io::stderr();
        let _ = write!(
            stderr,
            "\r{} [{}] {:5.1}% | {:<12} | {:.2}s{}   ",
            self.title,
            bar,
            clamped * 100.0,
            stage_label,
            elapsed_s,
            eta_str
        );
        let _ = stderr.flush();
        st.printed_any = true;
    }

    pub fn finish(&self, final_label: &str) {
        if !self.enabled {
            return;
        }
        let mut st = match self.state.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        if st.finished {
            return;
        }
        if st.printed_any {
            let elapsed_s = Instant::now().duration_since(self.start_tp).as_secs_f64();
            let mut stderr = std::io::stderr();
            let _ = writeln!(
                stderr,
                "\r{} [========================] 100.0% | {:<12} | {:.2}s            ",
                self.title, final_label, elapsed_s
            );
            let _ = stderr.flush();
        }
        st.finished = true;
    }
}

impl Drop for ProgressReporter {
    fn drop(&mut self) {
        self.finish("Done");
    }
}

pub trait PrimeInt: Copy + Ord + Send + Sync {
    const IS_U64: bool;
    fn to_u128(self) -> u128;
    fn to_u64(self) -> u64;
    fn from_u128(v: u128) -> Self;
    fn from_u64(v: u64) -> Self;
    fn div_u64(self, d: u64) -> Self;
    fn div_u128(self, d: u128) -> Self;
    fn div_self(self, d: Self) -> Self;
    fn fast_div(self, d: u64, recip: u64) -> u64;
    fn flat_phi_val(self, flat: &FlatPhiTable, a: u32) -> u128;
}

impl PrimeInt for u64 {
    const IS_U64: bool = true;
    #[inline(always)]
    fn to_u128(self) -> u128 {
        self as u128
    }
    #[inline(always)]
    fn to_u64(self) -> u64 {
        self
    }
    #[inline(always)]
    fn from_u128(v: u128) -> Self {
        v as u64
    }
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v
    }
    #[inline(always)]
    fn div_u64(self, d: u64) -> Self {
        self / d
    }
    #[inline(always)]
    fn div_u128(self, d: u128) -> Self {
        ((self as u128) / d) as u64
    }
    #[inline(always)]
    fn div_self(self, d: Self) -> Self {
        self / d
    }
    #[inline(always)]
    fn fast_div(self, d: u64, recip: u64) -> u64 {
        fast_div_u64(self, d, recip)
    }
    #[inline(always)]
    fn flat_phi_val(self, flat: &FlatPhiTable, a: u32) -> u128 {
        flat.phi_u64(self, a) as u128
    }
}

impl PrimeInt for u128 {
    const IS_U64: bool = false;
    #[inline(always)]
    fn to_u128(self) -> u128 {
        self
    }
    #[inline(always)]
    fn to_u64(self) -> u64 {
        self as u64
    }
    #[inline(always)]
    fn from_u128(v: u128) -> Self {
        v
    }
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v as u128
    }
    #[inline(always)]
    fn div_u64(self, d: u64) -> Self {
        self / (d as u128)
    }
    #[inline(always)]
    fn div_u128(self, d: u128) -> Self {
        self / d
    }
    #[inline(always)]
    fn div_self(self, d: Self) -> Self {
        self / d
    }
    #[inline(always)]
    fn fast_div(self, d: u64, _recip: u64) -> u64 {
        (self / (d as u128)) as u64
    }
    #[inline(always)]
    fn flat_phi_val(self, flat: &FlatPhiTable, a: u32) -> u128 {
        flat.phi(self, a)
    }
}

#[inline]
pub fn compute_gourdon_yz(x: u128, y_override: u64, z_override: u64) -> (u64, u64) {
    let c3 = icbrt(x);
    let s2 = isqrt(x);
    let bx = bit_length(x) as u64;

    let y = if y_override == 0 {
        let alpha_y = ((bx * bx) / 140).max(1);
        (c3.saturating_mul(alpha_y)).clamp(c3, s2)
    } else {
        y_override.clamp(c3, s2)
    };

    let z = if z_override == 0 {
        let z_mult = if bx >= 34 { 2 } else { 1 };
        (y.saturating_mul(z_mult)).clamp(y, s2)
    } else {
        z_override.clamp(y, s2)
    };
    (y, z)
}

pub struct GourdonDRContext {
    pub base_primes: Vec<u32>,
    pub pi_small: CompactPiTable,
    pub pi_limit: u64,
}

impl GourdonDRContext {
    pub fn new(
        max_x: u128,
        mut timings: Option<&mut StageTimings>,
        prog: Option<&ProgressReporter>,
    ) -> Self {
        let t0 = Instant::now();
        if let Some(p) = prog {
            p.update(0.02, "Base Sieve", true);
        }
        let s2 = isqrt(max_x);
        let (_y_need, z_need) = compute_gourdon_yz(max_x, 0, 0);
        let pi_limit = s2.min(z_need.max(65_536)).max(64);
        let parallel = get_num_threads() > 1;
        let base_primes = wheel210_sieve_up_to(pi_limit, parallel);
        let pi_small = CompactPiTable::build(pi_limit, &base_primes);

        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(ref mut st) = timings {
            st.init_ms += dt_ms;
            st.pi_table_bytes = pi_small.memory_bytes();
            st.base_primes_bytes = base_primes.len() * std::mem::size_of::<u32>();
        }
        if let Some(p) = prog {
            p.update(0.08, "Base Sieve", false);
        }
        Self {
            base_primes,
            pi_small,
            pi_limit,
        }
    }

    pub fn pi(
        &self,
        x: u128,
        y_override: u64,
        z_override: u64,
        timings: Option<&mut StageTimings>,
        prog: Option<&ProgressReporter>,
    ) -> u128 {
        if x <= u64::MAX as u128 {
            self.pi_gourdon_impl::<u64>(x as u64, y_override, z_override, timings, prog)
        } else {
            self.pi_gourdon_impl::<u128>(x, y_override, z_override, timings, prog)
        }
    }

    pub fn pi_gourdon_impl<U: PrimeInt>(
        &self,
        x: U,
        y_override: u64,
        z_override: u64,
        mut timings: Option<&mut StageTimings>,
        prog: Option<&ProgressReporter>,
    ) -> u128 {
        if let Some(ref mut st) = timings {
            st.pi_calls += 1;
        }
        let x128 = x.to_u128();
        if x128 <= self.pi_limit as u128 {
            return self.pi_small.pi(x128 as u64) as u128;
        }

        let flat_phi = get_flat_phi();
        let cache = get_cache_config();
        let presieve = get_wheel210_presieve();
        let nthreads = get_num_threads();
        let par = nthreads > 1;

        let c3 = icbrt(x128);
        let s2 = isqrt(x128);
        let r4 = iroot4(x128);

        let (y, z) = compute_gourdon_yz(x128, y_override, z_override);
        if let Some(ref mut st) = timings {
            st.y_used = y;
            st.z_used = z;
        }

        let ext_primes: Vec<u32>;
        let ext_pi: CompactPiTable;
        let required_lim = z.max(isqrt(x128 / (y as u128))).max(64);
        let (active_primes, pi_tab): (&[u32], &CompactPiTable) = if required_lim > self.pi_limit {
            ext_primes = wheel210_sieve_up_to(required_lim, par);
            ext_pi = CompactPiTable::build(required_lim, &ext_primes);
            (&ext_primes, &ext_pi)
        } else {
            (&self.base_primes, &self.pi_small)
        };

        let pr_ptr = active_primes;
        let u_lim = x.div_u64(z);
        let a = pi_tab.pi(y) as u64;
        let c = pi_tab.pi(c3) as u64;
        let d = pi_tab.pi(r4) as u64;

        // Stage 1: Parallel Wheel-30 FactorTable (0.533 * z bytes)
        let t_mu0 = Instant::now();
        if let Some(p) = prog {
            p.update(0.10, "W30 FactorTab", true);
        }

        let p_recip: Vec<u64> = if U::IS_U64 {
            if par && a >= 65_536 {
                (0..a as usize)
                    .into_par_iter()
                    .map(|idx| make_recip64(pr_ptr[idx] as u64))
                    .collect()
            } else {
                (0..a as usize)
                    .map(|idx| make_recip64(pr_ptr[idx] as u64))
                    .collect()
            }
        } else {
            Vec::new()
        };

        let n_ft = w30_count(z) as usize;
        let mut ft = vec![2u16; n_ft];
        if let Some(ref mut st) = timings {
            st.factor_table_bytes = ft.len() * std::mem::size_of::<u16>();
        }

        let root_z = isqrt_u64(z);
        let p_lpf_lim = root_z.min(y);
        let pi_z = pi_tab.pi(z) as u64;
        let pi_7_idx = 3u64;
        let pi_root_z = (pi_tab.pi(p_lpf_lim) as u64).max(pi_7_idx);

        const FT_CHUNK: usize = 65_536;
        let ft_chunks = (n_ft + FT_CHUNK - 1) / FT_CHUNK;

        let fill_ft_chunk = |(ch, chunk): (usize, &mut [u16])| {
            let ch_lo = ch * FT_CHUNK;
            let ch_hi = ch_lo + chunk.len();
            if ch_lo >= ch_hi {
                return;
            }
            let lo_val = w30_val(ch_lo) as u64;
            let hi_val = w30_val(ch_hi - 1) as u64;

            for idx in pi_7_idx..pi_root_z {
                let p = pr_ptr[idx as usize] as u64;
                if p > hi_val {
                    break;
                }
                let q_p = p / 30;
                let a_p = W30_RES_IDX[(p - q_p * 30) as usize] as usize;
                let q8 = 8 * q_p;
                let step_add = &W30_STEP_ADD[a_p];
                let p_even = (p & !1u64) as u16;
                let k_p = w30_count(p) - 1;

                let q_min = (lo_val + p - 1) / p;
                let j_lo = w30_count(q_min - 1);
                let q_q = j_lo >> 3;
                let mut t = (j_lo & 7) as usize;
                let mut k = 8 * (p * q_q + q_p * (W30_RES[t] as u64)) + (W30_BASE_IDX[a_p][t] as u64);

                while (k as usize) < ch_hi {
                    let kl = (k as usize) - ch_lo;
                    let cur = chunk[kl];
                    if cur != 0 {
                        let flipped = cur ^ 1;
                        if k > k_p && (cur & !1u16) == 2 {
                            chunk[kl] = p_even | (flipped & 1);
                        } else {
                            chunk[kl] = flipped;
                        }
                    }
                    k += q8 * (W30_GAP[t] as u64) + (step_add[t] as u64);
                    t += 1;
                    if t == 8 {
                        t = 0;
                    }
                }

                let p2 = p * p;
                if p2 <= hi_val {
                    let q_p2 = p2 / 30;
                    let a_p2 = W30_RES_IDX[(p2 - q_p2 * 30) as usize] as usize;
                    let q8_2 = 8 * q_p2;
                    let st2 = &W30_STEP_ADD[a_p2];
                    let qm2 = (lo_val + p2 - 1) / p2;
                    let jl2 = w30_count(qm2 - 1);
                    let qq2 = jl2 >> 3;
                    let mut t2 = (jl2 & 7) as usize;
                    let mut k2 =
                        8 * (p2 * qq2 + q_p2 * (W30_RES[t2] as u64)) + (W30_BASE_IDX[a_p2][t2] as u64);
                    while (k2 as usize) < ch_hi {
                        chunk[(k2 as usize) - ch_lo] = 0;
                        k2 += q8_2 * (W30_GAP[t2] as u64) + (st2[t2] as u64);
                        t2 += 1;
                        if t2 == 8 {
                            t2 = 0;
                        }
                    }
                }
            }

            let b_hi_val = y.min(hi_val);
            if b_hi_val > p_lpf_lim && b_hi_val >= 7 {
                let div7_hi = hi_val / 7;
                let b_mul_lim = b_hi_val.min(div7_hi);
                let pi_b_mul = if b_mul_lim > p_lpf_lim && b_mul_lim >= 7 {
                    pi_tab.pi(b_mul_lim) as u64
                } else {
                    pi_root_z
                };
                for idx in pi_root_z..pi_b_mul {
                    let p = pr_ptr[idx as usize] as u64;
                    let q_p = p / 30;
                    let a_p = W30_RES_IDX[(p - q_p * 30) as usize] as usize;
                    let q8 = 8 * q_p;
                    let step_add = &W30_STEP_ADD[a_p];
                    let q_min = (lo_val + p - 1) / p;
                    let j_lo = w30_count(q_min - 1);
                    let q_q = j_lo >> 3;
                    let mut t = (j_lo & 7) as usize;
                    let mut k =
                        8 * (p * q_q + q_p * (W30_RES[t] as u64)) + (W30_BASE_IDX[a_p][t] as u64);
                    while (k as usize) < ch_hi {
                        let kl = (k as usize) - ch_lo;
                        if chunk[kl] != 0 {
                            chunk[kl] ^= 1;
                        }
                        k += q8 * (W30_GAP[t] as u64) + (step_add[t] as u64);
                        t += 1;
                        if t == 8 {
                            t = 0;
                        }
                    }
                }
                let single_lo = (p_lpf_lim + 1).max(div7_hi + 1).max(lo_val).max(7);
                if single_lo <= b_hi_val {
                    let idx_s = pi_tab.pi(single_lo - 1) as u64;
                    let idx_e = pi_tab.pi(b_hi_val) as u64;
                    for idx in idx_s..idx_e {
                        let kl = (w30_count(pr_ptr[idx as usize] as u64) - 1) as usize - ch_lo;
                        if chunk[kl] != 0 {
                            chunk[kl] ^= 1;
                        }
                    }
                }
            }

            if hi_val > y && hi_val >= 7 && a < pi_z {
                let c_start_idx = a.max(pi_7_idx);
                let div7_hi = hi_val / 7;
                let c_mul_lim = hi_val.min(div7_hi);
                let pi_c_mul = if c_mul_lim > y && c_mul_lim >= 7 {
                    pi_tab.pi(c_mul_lim) as u64
                } else {
                    c_start_idx
                };
                for idx in c_start_idx..pi_c_mul {
                    let p = pr_ptr[idx as usize] as u64;
                    let q_p = p / 30;
                    let a_p = W30_RES_IDX[(p - q_p * 30) as usize] as usize;
                    let q8 = 8 * q_p;
                    let step_add = &W30_STEP_ADD[a_p];
                    let q_min = (lo_val + p - 1) / p;
                    let j_lo = w30_count(q_min - 1);
                    let q_q = j_lo >> 3;
                    let mut t = (j_lo & 7) as usize;
                    let mut k =
                        8 * (p * q_q + q_p * (W30_RES[t] as u64)) + (W30_BASE_IDX[a_p][t] as u64);
                    while (k as usize) < ch_hi {
                        chunk[(k as usize) - ch_lo] = 0;
                        k += q8 * (W30_GAP[t] as u64) + (step_add[t] as u64);
                        t += 1;
                        if t == 8 {
                            t = 0;
                        }
                    }
                }
                let single_lo = (y + 1).max(div7_hi + 1).max(lo_val).max(7);
                if single_lo <= hi_val {
                    let idx_s = pi_tab.pi(single_lo - 1) as u64;
                    let idx_e = pi_tab.pi(hi_val) as u64;
                    for idx in idx_s..idx_e {
                        let kl = (w30_count(pr_ptr[idx as usize] as u64) - 1) as usize - ch_lo;
                        chunk[kl] = 0;
                    }
                }
            }
        };

        if par && ft_chunks >= 2 {
            ft.par_chunks_mut(FT_CHUNK)
                .enumerate()
                .for_each(fill_ft_chunk);
        } else {
            ft.chunks_mut(FT_CHUNK)
                .enumerate()
                .for_each(fill_ft_chunk);
        }

        let t_mu1 = Instant::now();
        if let Some(ref mut st) = timings {
            st.mu_ms += t_mu1.duration_since(t_mu0).as_secs_f64() * 1000.0;
        }

        // Stage 2: Parallel Ordinary Leaves Phi_0 via Wheel-30 FactorTable
        if let Some(p) = prog {
            p.update(0.15, "Phi_0", false);
        }
        #[derive(Clone, Copy)]
        struct Div30<U> {
            mu: i8,
            xd: U,
            zd: u64,
        }
        let d30_specs: [(u64, i8, u64); 8] = [
            (1, 1, 1),
            (2, -1, 2),
            (3, -1, 3),
            (5, -1, 5),
            (6, 1, 3),
            (10, 1, 5),
            (15, 1, 5),
            (30, -1, 5),
        ];
        let mut d30_act: Vec<Div30<U>> = Vec::with_capacity(8);
        for &(dv, mu_d, max_p) in &d30_specs {
            let zd = z / dv;
            if max_p <= y && zd >= 1 {
                d30_act.push(Div30 {
                    mu: mu_d,
                    xd: x.div_u64(dv),
                    zd,
                });
            }
        }

        let phi0_chunk = |(ch, chunk): (usize, &[u16])| -> i128 {
            let base_k = ch * 16_384;
            let mut acc = 0i128;
            for (i, &val) in chunk.iter().enumerate() {
                if val == 0 {
                    continue;
                }
                let m = w30_val(base_k + i) as u64;
                let mm: i128 = if (val & 1) != 0 { -1 } else { 1 };
                let mut sub = 0i128;
                for e in &d30_act {
                    if m <= e.zd {
                        sub += (e.mu as i128) * (e.xd.div_u64(m).to_u128() as i128);
                    }
                }
                acc += mm * sub;
            }
            acc
        };

        let phi0: i128 = if par && n_ft >= 65_536 {
            ft.par_chunks(16_384).enumerate().map(phi0_chunk).sum()
        } else {
            ft.chunks(16_384).enumerate().map(phi0_chunk).sum()
        };

        let t_phi1 = Instant::now();
        if let Some(ref mut st) = timings {
            st.phi0_ms += t_phi1.duration_since(t_mu1).as_secs_f64() * 1000.0;
        }

        // Stage 3: Single-Prime Special Leaves S1 + C2 (L2 C2_low + Odd L1d C2_high)
        if let Some(p) = prog {
            p.update(0.18, "C2 Leaves", true);
        }
        let mut s1 = 0i128;
        for b in (c + 1)..=a {
            let pb = pr_ptr[(b - 1) as usize] as u64;
            let j_min = (b + 1).max((pi_tab.pi(z / pb) as u64) + 1);
            if j_min <= a {
                s1 += (a - j_min + 1) as i128;
            }
        }

        #[derive(Clone, Copy)]
        struct C2HighTask<U> {
            xp: U,
            j_lo: u64,
            j_hi: u64,
            u_min: u64,
            u_max: u64,
        }

        let b_prime_start = d.min(7) + 1;
        let eval_c2_b = |b: u64| -> (i128, i128, Option<C2HighTask<U>>) {
            let pb = pr_ptr[(b - 1) as usize] as u64;
            let xp = x.div_u64(pb);
            let j_min = (b + 1).max((pi_tab.pi(z / pb) as u64) + 1);
            if j_min > a {
                return (0, 0, None);
            }

            let w1 = xp.div_u64(pb);
            let w1_cap = if w1.to_u128() >= (y as u128) {
                y
            } else {
                w1.to_u64()
            };
            let j_mid = a.min(pi_tab.pi(w1_cap) as u64);

            let mut local_s1 = 0i128;
            let triv_start = j_min.max(j_mid + 1);
            if triv_start <= a {
                local_s1 += (a - triv_start + 1) as i128;
            }

            let mut j_lo = j_min;
            if b <= d {
                let w2 = w1.div_u64(pb);
                if w2.to_u128() >= (y as u128) {
                    return (local_s1, 0, None);
                }
                j_lo = j_lo.max((pi_tab.pi(w2.to_u64()) as u64) + 1);
            }
            if j_lo > j_mid {
                return (local_s1, 0, None);
            }

            let mut local_c2 = 0i128;
            let mut high_task = None;
            let mut j_low_start = j_lo;

            if z < s2 {
                let qz = xp.div_u64(z + 1);
                let j_hi_end = if qz.to_u128() >= (y as u128) {
                    j_mid
                } else {
                    j_mid.min(pi_tab.pi(qz.to_u64()) as u64)
                };
                if j_lo <= j_hi_end {
                    let cnt_hi = j_hi_end - j_lo + 1;
                    local_c2 += (cnt_hi as i128) * (2i128 - (b as i128));
                    high_task = Some(C2HighTask {
                        xp,
                        j_lo,
                        j_hi: j_hi_end,
                        u_min: xp.div_u64(pr_ptr[(j_hi_end - 1) as usize] as u64).to_u64(),
                        u_max: xp.div_u64(pr_ptr[(j_lo - 1) as usize] as u64).to_u64(),
                    });
                    j_low_start = j_hi_end + 1;
                }
            }

            if j_low_start > j_mid {
                return (local_s1, local_c2, high_task);
            }

            let mut j = j_low_start;
            let total_j = j_mid - j + 1;
            let mut sum_pi = 0u64;

            let p_clust = isqrt(xp.to_u128()).saturating_mul(5);
            let j_direct_end = if p_clust >= y {
                j_mid
            } else {
                j_mid.min(pi_tab.pi(p_clust) as u64)
            };

            if U::IS_U64 {
                let xp64 = xp.to_u64();
                let mut s0 = 0u64;
                let mut s1a = 0u64;
                let mut s2a = 0u64;
                let mut s3a = 0u64;
                while j + 3 <= j_direct_end {
                    let i0 = (j - 1) as usize;
                    let u0 = fast_div_u64(xp64, pr_ptr[i0] as u64, p_recip[i0]);
                    let u1 = fast_div_u64(xp64, pr_ptr[i0 + 1] as u64, p_recip[i0 + 1]);
                    let u2 = fast_div_u64(xp64, pr_ptr[i0 + 2] as u64, p_recip[i0 + 2]);
                    let u3 = fast_div_u64(xp64, pr_ptr[i0 + 3] as u64, p_recip[i0 + 3]);
                    s0 += pi_tab.pi(u0) as u64;
                    s1a += pi_tab.pi(u1) as u64;
                    s2a += pi_tab.pi(u2) as u64;
                    s3a += pi_tab.pi(u3) as u64;
                    j += 4;
                }
                sum_pi += s0 + s1a + s2a + s3a;
                while j <= j_direct_end {
                    let idx = (j - 1) as usize;
                    let u = fast_div_u64(xp64, pr_ptr[idx] as u64, p_recip[idx]);
                    sum_pi += pi_tab.pi(u) as u64;
                    j += 1;
                }
            } else {
                while j <= j_direct_end {
                    let u = xp.div_u64(pr_ptr[(j - 1) as usize] as u64).to_u64();
                    sum_pi += pi_tab.pi(u) as u64;
                    j += 1;
                }
            }

            while j <= j_mid {
                let idx = (j - 1) as usize;
                let pj = pr_ptr[idx] as u64;
                let u = if U::IS_U64 {
                    xp.fast_div(pj, p_recip[idx])
                } else {
                    xp.div_u64(pj).to_u64()
                };
                let k = pi_tab.pi(u) as u64;
                let pk = pr_ptr[(k - 1) as usize] as u64;
                let qlim_u128 = if U::IS_U64 && k <= a {
                    xp.fast_div(pk, p_recip[(k - 1) as usize]) as u128
                } else {
                    xp.div_u64(pk).to_u128()
                };
                let q_cap = if qlim_u128 >= (y as u128) {
                    y
                } else {
                    qlim_u128 as u64
                };
                let j_end = j_mid.min(pi_tab.pi(q_cap) as u64);
                sum_pi += (j_end - j + 1) * k;
                j = j_end + 1;
            }

            local_c2 += (sum_pi as i128) + (total_j as i128) * (2i128 - (b as i128));
            (local_s1, local_c2, high_task)
        };

        let c2_low_results: Vec<(i128, i128, Option<C2HighTask<U>>)> = if b_prime_start <= c {
            let n_b = c - b_prime_start + 1;
            if par && n_b >= 128 {
                (b_prime_start..=c).into_par_iter().map(eval_c2_b).collect()
            } else {
                (b_prime_start..=c).map(eval_c2_b).collect()
            }
        } else {
            Vec::new()
        };

        let mut c2 = 0i128;
        let mut c2_high_tasks = Vec::new();
        for (ls1, lc2, ht) in c2_low_results {
            s1 += ls1;
            c2 += lc2;
            if let Some(t) = ht {
                c2_high_tasks.push(t);
            }
        }

        // Stage 3B: Division-Free Odd-Only L1d C2_high over (z, s2] + Exact b_max
        let mut b_max = pi_tab.pi(z) as u64;
        let s2_is_prime: bool;

        if z == s2 {
            s2_is_prime = s2 >= 2 && pi_tab.pi(s2) > pi_tab.pi(s2 - 1);
        } else {
            let odd_pre = get_odd_presieve();
            let ac_start = z + 1;
            const AC_SEG: u64 = 131_072;
            let n_segs = ((s2 - ac_start) / AC_SEG + 1) as usize;
            let n_ch = if par && n_segs >= 2 {
                n_segs.min(nthreads * 4)
            } else {
                1
            };

            let run_ac_chunk = |ch: usize| -> (u64, u64, i128, bool) {
                let s_lo = (ch * n_segs) / n_ch;
                let s_hi = ((ch + 1) * n_segs) / n_ch;
                let ch_low = ac_start + (s_lo as u64) * AC_SEG;
                let ch_high = if s_hi == n_segs {
                    s2
                } else {
                    ac_start + (s_hi as u64) * AC_SEG - 1
                };
                if ch_low > ch_high {
                    return (0, 0, 0, false);
                }

                struct OddPrimeState {
                    p: u32,
                    next_off: u64,
                }
                let ch_odd_lo = ch_low | 1;
                let lim_p = isqrt_u64(ch_high);
                let mut odd_states = Vec::with_capacity(pi_tab.pi(lim_p) as usize);
                for &p32 in pr_ptr {
                    let p = p32 as u64;
                    if p <= OddPresieve::MAX_PRESIEVE_P {
                        continue;
                    }
                    if p > lim_p {
                        break;
                    }
                    let mut m = ((ch_odd_lo + p - 1) / p) * p;
                    if m < p * p {
                        m = p * p;
                    }
                    if (m & 1) == 0 {
                        m += p;
                    }
                    if m > ch_high {
                        continue;
                    }
                    odd_states.push(OddPrimeState {
                        p: p32,
                        next_off: (m - ch_odd_lo) >> 1,
                    });
                }

                let ch_tasks: Vec<usize> = c2_high_tasks
                    .iter()
                    .enumerate()
                    .filter_map(|(ti, tk)| {
                        if tk.u_min <= ch_high && tk.u_max >= ch_low {
                            Some(ti)
                        } else {
                            None
                        }
                    })
                    .collect();

                let mut local_pi = 0u64;
                let mut local_q = 0u64;
                let mut local_c2 = 0i128;
                let mut last_s2_prime = false;
                let mut seg_bits = Vec::new();
                let mut word_pref = Vec::new();

                for s in s_lo..s_hi {
                    let low = ac_start + (s as u64) * AC_SEG;
                    let high = if s + 1 == n_segs {
                        s2
                    } else {
                        ac_start + ((s + 1) as u64) * AC_SEG - 1
                    };

                    let has_two = u32::from(low <= 2 && high >= 2);
                    let odd_lo = low | 1;
                    let odd_hi = if high >= odd_lo { (high - 1) | 1 } else { 0 };
                    let n_odd = if high >= odd_lo {
                        (((odd_hi - odd_lo) >> 1) + 1) as usize
                    } else {
                        0
                    };

                    let seg_odd_alive = if n_odd > 0 {
                        let bit_start = odd_lo >> 1;
                        odd_pre.fill_presieve_3_to_29(bit_start, n_odd, &mut seg_bits);
                        OddPresieve::restore_small_odd_primes(odd_lo, odd_hi, &mut seg_bits);

                        for st in &mut odd_states {
                            if st.next_off >= (n_odd as u64) {
                                st.next_off -= n_odd as u64;
                                continue;
                            }
                            let mut idx = st.next_off as usize;
                            let p = st.p as usize;
                            let p4 = p << 2;
                            while idx + p4 < n_odd {
                                seg_bits[idx >> 6] &= !(1u64 << (idx & 63));
                                let i1 = idx + p;
                                seg_bits[i1 >> 6] &= !(1u64 << (i1 & 63));
                                let i2 = i1 + p;
                                seg_bits[i2 >> 6] &= !(1u64 << (i2 & 63));
                                let i3 = i2 + p;
                                seg_bits[i3 >> 6] &= !(1u64 << (i3 & 63));
                                idx += p4;
                            }
                            while idx < n_odd {
                                seg_bits[idx >> 6] &= !(1u64 << (idx & 63));
                                idx += p;
                            }
                            st.next_off = (idx - n_odd) as u64;
                        }

                        let nw = (n_odd + 63) >> 6;
                        build_word_prefix_simd(&seg_bits[..nw], &mut word_pref)
                    } else {
                        0
                    };

                    let seg_pi_delta = |u: u64| -> u32 {
                        let t2 = u32::from(has_two != 0 && u >= 2);
                        if n_odd == 0 || u < odd_lo {
                            return t2;
                        }
                        let pos = ((u + 2 - odd_lo) >> 1) as usize;
                        t2 + word_pref[pos >> 6]
                            + mask_low_bits(seg_bits[pos >> 6], (pos & 63) as u32).count_ones()
                    };

                    if !ch_tasks.is_empty() {
                        for &ti in &ch_tasks {
                            let tk = c2_high_tasks[ti];
                            if tk.u_min > high || tk.u_max < low {
                                continue;
                            }
                            let q_lo = tk.xp.div_u64(high + 1);
                            if q_lo.to_u128() >= (y as u128) {
                                continue;
                            }
                            let j1 = tk.j_lo.max((pi_tab.pi(q_lo.to_u64()) as u64) + 1);
                            let q_hi = tk.xp.div_u64(low);
                            let j2 = tk.j_hi.min(if q_hi.to_u128() >= (y as u128) {
                                a
                            } else {
                                pi_tab.pi(q_hi.to_u64()) as u64
                            });
                            if j1 > j2 {
                                continue;
                            }

                            let q_cnt = j2 - j1 + 1;
                            let mut seg_sum = 0u64;

                            if U::IS_U64 {
                                let xp64 = tk.xp.to_u64();
                                if has_two == 0 && odd_lo >= 3 && high <= u32::MAX as u64 {
                                    let sub_c = (odd_lo - 2) as u32;
                                    let mut j = j1;
                                    let mut a0 = 0u64;
                                    let mut a1 = 0u64;
                                    let mut a2 = 0u64;
                                    let mut a3 = 0u64;
                                    while j + 3 <= j2 {
                                        let i0 = (j - 1) as usize;
                                        let u0 = fast_div_u64(xp64, pr_ptr[i0] as u64, p_recip[i0]) as u32;
                                        let u1 = fast_div_u64(xp64, pr_ptr[i0 + 1] as u64, p_recip[i0 + 1]) as u32;
                                        let u2 = fast_div_u64(xp64, pr_ptr[i0 + 2] as u64, p_recip[i0 + 2]) as u32;
                                        let u3 = fast_div_u64(xp64, pr_ptr[i0 + 3] as u64, p_recip[i0 + 3]) as u32;
                                        let p0 = ((u0 - sub_c) >> 1) as usize;
                                        let p1 = ((u1 - sub_c) >> 1) as usize;
                                        let p2 = ((u2 - sub_c) >> 1) as usize;
                                        let p3 = ((u3 - sub_c) >> 1) as usize;
                                        a0 += (word_pref[p0 >> 6]
                                            + mask_low_bits(seg_bits[p0 >> 6], (p0 & 63) as u32).count_ones())
                                            as u64;
                                        a1 += (word_pref[p1 >> 6]
                                            + mask_low_bits(seg_bits[p1 >> 6], (p1 & 63) as u32).count_ones())
                                            as u64;
                                        a2 += (word_pref[p2 >> 6]
                                            + mask_low_bits(seg_bits[p2 >> 6], (p2 & 63) as u32).count_ones())
                                            as u64;
                                        a3 += (word_pref[p3 >> 6]
                                            + mask_low_bits(seg_bits[p3 >> 6], (p3 & 63) as u32).count_ones())
                                            as u64;
                                        j += 4;
                                    }
                                    seg_sum += a0 + a1 + a2 + a3;
                                    while j <= j2 {
                                        let idx = (j - 1) as usize;
                                        let u = fast_div_u64(xp64, pr_ptr[idx] as u64, p_recip[idx]) as u32;
                                        let ps = ((u - sub_c) >> 1) as usize;
                                        seg_sum += (word_pref[ps >> 6]
                                            + mask_low_bits(seg_bits[ps >> 6], (ps & 63) as u32).count_ones())
                                            as u64;
                                        j += 1;
                                    }
                                } else {
                                    for j in j1..=j2 {
                                        let idx = (j - 1) as usize;
                                        let u = fast_div_u64(xp64, pr_ptr[idx] as u64, p_recip[idx]);
                                        seg_sum += seg_pi_delta(u) as u64;
                                    }
                                }
                            } else {
                                for j in j1..=j2 {
                                    let u = tk.xp.div_u64(pr_ptr[(j - 1) as usize] as u64).to_u64();
                                    seg_sum += seg_pi_delta(u) as u64;
                                }
                            }

                            local_c2 += (local_pi as i128) * (q_cnt as i128) + (seg_sum as i128);
                            local_q += q_cnt;
                        }
                    }

                    if high == s2 {
                        let pi_s2 = seg_pi_delta(s2);
                        let pi_s2m1 = if s2 > low { seg_pi_delta(s2 - 1) } else { 0 };
                        last_s2_prime = pi_s2 > pi_s2m1;
                    }

                    local_pi += (has_two as u64) + (seg_odd_alive as u64);
                }
                (local_pi, local_q, local_c2, last_s2_prime)
            };

            let ch_res: Vec<(u64, u64, i128, bool)> = if n_ch > 1 {
                (0..n_ch).into_par_iter().map(run_ac_chunk).collect()
            } else {
                (0..n_ch).map(run_ac_chunk).collect()
            };

            let mut running_pi = pi_tab.pi(z) as u64;
            let mut last_flag = false;
            for (pr_cnt, q_cnt, c2_sum, s2_fl) in ch_res {
                c2 += (running_pi as i128) * (q_cnt as i128) + c2_sum;
                running_pi += pr_cnt;
                if s2_fl {
                    last_flag = true;
                }
            }
            b_max = running_pi;
            s2_is_prime = last_flag;
        }

        let t_c2 = Instant::now();
        if let Some(ref mut st) = timings {
            st.c2_ms += t_c2.duration_since(t_phi1).as_secs_f64() * 1000.0;
        }

        // Stage 4: Parallel Tiny Special Leaves D_tiny via Wheel-30 FactorTable
        if let Some(p) = prog {
            p.update(0.46, "D_tiny", false);
        }
        let d_tiny = d.min(7);
        let d_tiny_sum: i128 = if d_tiny >= 1 {
            let mut tiny_p = [0u64; 8];
            let mut tiny_xp = [U::from_u64(0); 8];
            let mut tiny_nmin = [0u64; 8];
            for b in 1..=d_tiny {
                let bu = b as usize;
                let pb = pr_ptr[bu - 1] as u64;
                tiny_p[bu] = pb;
                tiny_xp[bu] = x.div_u64(pb);
                tiny_nmin[bu] = z / pb + 1;
            }

            #[derive(Clone, Copy)]
            struct TinyD<U> {
                mu: i8,
                xp_d: U,
                m_lo: u64,
                m_hi: u64,
            }
            let mut b1_divs: Vec<TinyD<U>> = Vec::with_capacity(4);
            let z_div2 = z / 2;
            for (dv, mu_d, mp) in [(1u64, 1i8, 1u64), (3, -1, 3), (5, -1, 5), (15, 1, 5)] {
                if mp <= y {
                    let m_lo = z_div2 / dv + 1;
                    let m_hi = z / dv;
                    if m_lo <= m_hi {
                        b1_divs.push(TinyD {
                            mu: mu_d,
                            xp_d: tiny_xp[1].div_u64(dv),
                            m_lo,
                            m_hi,
                        });
                    }
                }
            }

            let mut b2_divs: Vec<TinyD<U>> = Vec::with_capacity(2);
            if d_tiny >= 2 {
                let z_div3 = z / 3;
                for (dv, mu_d, mp) in [(1u64, 1i8, 1u64), (5, -1, 5)] {
                    if mp <= y {
                        let m_lo = z_div3 / dv + 1;
                        let m_hi = z / dv;
                        if m_lo <= m_hi {
                            b2_divs.push(TinyD {
                                mu: mu_d,
                                xp_d: tiny_xp[2].div_u64(dv),
                                m_lo,
                                m_hi,
                            });
                        }
                    }
                }
            }

            let dt_chunk = |(ch, chunk): (usize, &[u16])| -> i128 {
                let base_k = ch * 16_384;
                let mut acc = 0i128;
                for (i, &val) in chunk.iter().enumerate() {
                    if val == 0 {
                        continue;
                    }
                    let m = w30_val(base_k + i) as u64;
                    let mm: i128 = if (val & 1) != 0 { -1 } else { 1 };
                    let mut contrib = 0i128;

                    for e in &b1_divs {
                        if m >= e.m_lo && m <= e.m_hi {
                            contrib += (e.mu as i128) * (e.xp_d.div_u64(m).to_u128() as i128);
                        }
                    }
                    for e in &b2_divs {
                        if m >= e.m_lo && m <= e.m_hi {
                            let u = e.xp_d.div_u64(m).to_u128();
                            contrib += (e.mu as i128) * (((u + 1) >> 1) as i128);
                        }
                    }
                    if d_tiny >= 3 && m > 1 {
                        let masked = (val & !1u16) as u64;
                        let true_lpf = if masked == 2 { m } else { masked | 1 };
                        for b in 3..=d_tiny {
                            let bu = b as usize;
                            if true_lpf <= tiny_p[bu] {
                                break;
                            }
                            if m < tiny_nmin[bu] {
                                continue;
                            }
                            let u = tiny_xp[bu].div_u64(m);
                            contrib += u.flat_phi_val(flat_phi, (b - 1) as u32) as i128;
                        }
                    }
                    acc -= mm * contrib;
                }
                acc
            };

            if par && n_ft >= 65_536 {
                ft.par_chunks(16_384).enumerate().map(dt_chunk).sum()
            } else {
                ft.chunks(16_384).enumerate().map(dt_chunk).sum()
            }
        } else {
            0
        };

        let t_dt = Instant::now();
        if let Some(ref mut st) = timings {
            st.dtiny_ms += t_dt.duration_since(t_c2).as_secs_f64() * 1000.0;
        }

        // Stage 5: Build 8-Tier lpf-Partitioned SfScan & Parallel Composite C1
        if let Some(p) = prog {
            p.update(0.52, "C1 Leaves", false);
        }
        #[derive(Clone, Copy)]
        struct SfScan {
            n: u32,
            lpf_mu: u32,
        }
        const NUM_LPF_TIERS: usize = 8;
        const TIER_MAX_LPF: [u32; NUM_LPF_TIERS] = [53, 97, 173, 313, 541, 941, 1583, u32::MAX];
        let mut tier_scan: [Vec<SfScan>; NUM_LPF_TIERS] = Default::default();
        let mut tier_rec: [Vec<u64>; NUM_LPF_TIERS] = Default::default();

        if d >= 8 {
            for (k, &val) in ft.iter().enumerate().skip(1) {
                if val == 0 {
                    continue;
                }
                let m = w30_val(k);
                let masked = (val & !1u16) as u32;
                let true_lpf = if masked == 2 { m } else { masked | 1 };
                if true_lpf <= 19 {
                    continue;
                }
                let mut ti = 0usize;
                while true_lpf > TIER_MAX_LPF[ti] {
                    ti += 1;
                }
                tier_scan[ti].push(SfScan {
                    n: m,
                    lpf_mu: (true_lpf << 1) | ((val & 1) as u32),
                });
            }
        }
        drop(ft);

        let mut c1 = 0i128;
        if d >= 8 {
            let p_d = pr_ptr[(d - 1) as usize] as u64;
            for ti in 0..NUM_LPF_TIERS {
                let tv = &tier_scan[ti];
                let tlen = tv.len();
                if tlen == 0 {
                    continue;
                }
                if U::IS_U64 {
                    tier_rec[ti] = if par && tlen >= 32_768 {
                        tv.par_iter().map(|e| make_recip64(e.n as u64)).collect()
                    } else {
                        tv.iter().map(|e| make_recip64(e.n as u64)).collect()
                    };
                }

                let eval_c1_chunk = |chunk: &[SfScan]| -> i128 {
                    let mut acc = 0i128;
                    for &e in chunk {
                        let m = e.n as u64;
                        let lpf_m = (e.lpf_mu >> 1) as u64;
                        if lpf_m >= m {
                            continue;
                        }
                        let b_hi = d.min((pi_tab.pi(lpf_m) as u64) - 1);
                        if b_hi < 8 {
                            continue;
                        }
                        let xm = x.div_u64(m);
                        let p_hi = pr_ptr[(b_hi - 1) as usize] as u128;
                        if p_hi * p_hi * p_hi <= xm.to_u128() {
                            continue;
                        }
                        let b_z = (pi_tab.pi(z / m) as u64) + 1;
                        let r3_m = icbrt(xm.to_u128());
                        let b_c1 = if r3_m >= p_d {
                            d + 1
                        } else {
                            (pi_tab.pi(r3_m) as u64) + 1
                        };
                        let b_lo = 8u64.max(b_z).max(b_c1);
                        if b_lo > b_hi {
                            continue;
                        }
                        let mut sub = 0i128;
                        for b in b_lo..=b_hi {
                            let idx = (b - 1) as usize;
                            let pb = pr_ptr[idx] as u64;
                            let u = if U::IS_U64 {
                                xm.fast_div(pb, p_recip[idx])
                            } else {
                                xm.div_u64(pb).to_u64()
                            };
                            sub += (2 + (pi_tab.pi(u) as u64) - b) as i128;
                        }
                        if (e.lpf_mu & 1) != 0 {
                            acc += sub;
                        } else {
                            acc -= sub;
                        }
                    }
                    acc
                };

                let tier_c1: i128 = if par && tlen >= 16_384 {
                    tv.par_chunks(1024).map(eval_c1_chunk).sum()
                } else {
                    eval_c1_chunk(tv)
                };
                c1 += tier_c1;
            }
        }
        let t_c1 = Instant::now();
        if let Some(ref mut st) = timings {
            st.c1_ms += t_c1.duration_since(t_dt).as_secs_f64() * 1000.0;
        }

        // Stage 6: 8-Tier Pre-Filtered Front-Loaded Convex Rayon Parallel D_hard
        if let Some(p) = prog {
            p.update(0.56, "D_hard Sieve", true);
        }
        let mut d_hard_sum = 0i128;
        if d >= 8 {
            let du = d as usize;
            let mut m_lo_hard = vec![0u32; du + 1];
            let mut m_hi_hard = vec![0u32; du + 1];
            let mut u_max_hard = vec![U::from_u64(0); du + 1];
            let mut b_start_tier = vec![NUM_LPF_TIERS as u8; du + 1];
            let mut d_hard = 0u64;

            for b in 8..=d {
                let bu = b as usize;
                let pb = pr_ptr[bu - 1] as u64;
                let p_next = pr_ptr[bu] as u64;
                let m_lo = (z / pb + 1).max(p_next);
                let xp = x.div_u64(pb);
                let xp3 = xp.div_u128((pb as u128) * (pb as u128));
                let m_hi = if xp3.to_u128() >= (z as u128) {
                    z
                } else {
                    xp3.to_u64()
                };

                if m_lo <= m_hi {
                    let mut ts = 0usize;
                    while ts < NUM_LPF_TIERS && (TIER_MAX_LPF[ts] as u64) <= pb {
                        ts += 1;
                    }
                    let mut any_valid = false;
                    for ti in ts..NUM_LPF_TIERS {
                        let tv = &tier_scan[ti];
                        if tv.is_empty() {
                            continue;
                        }
                        let cnt = tv.partition_point(|e| (e.n as u64) <= m_hi);
                        if cnt > 0 && (tv[cnt - 1].n as u64) >= m_lo {
                            any_valid = true;
                            break;
                        }
                    }
                    if any_valid {
                        m_lo_hard[bu] = m_lo as u32;
                        m_hi_hard[bu] = m_hi as u32;
                        u_max_hard[bu] = xp.div_u64(m_lo);
                        b_start_tier[bu] = ts as u8;
                        d_hard = b;
                    }
                }
            }

            if d_hard >= 8 {
                let presieve_b_lim = Wheel210Presieve::DHARD_PRESIEVE_MAX_B;
                let seg_len = 210 * cache.d_hard_wheels;
                let total_segs = ((u_lim.to_u128() - 1) / (seg_len as u128) + 1) as usize;
                let target_chunks = if par && total_segs >= 3 && d_hard >= 80 {
                    total_segs.min(nthreads * 8)
                } else {
                    1
                };

                let mut ch_bounds = Vec::with_capacity(target_chunks + 1);
                ch_bounds.push(0usize);
                if target_chunks == 1 {
                    ch_bounds.push(total_segs);
                } else {
                    let tc = target_chunks as u128;
                    let denom = isqrt(tc * tc * tc) as u128;
                    for k in 1..target_chunks {
                        let ku = k as u128;
                        let num = isqrt(ku * ku * ku) as u128;
                        let mut pos = (((total_segs as u128) * num) / denom) as usize;
                        let min_p = *ch_bounds.last().unwrap() + 1;
                        let max_p = total_segs - (target_chunks - k);
                        pos = pos.clamp(min_p, max_p);
                        ch_bounds.push(pos);
                    }
                    ch_bounds.push(total_segs);
                }
                let num_chunks = ch_bounds.len() - 1;
                let segs_done = AtomicUsize::new(0);

                struct DHardChunkOut {
                    active_d: usize,
                    local_sum: i128,
                    local_prev: Vec<u128>,
                    local_mu: Vec<i64>,
                }

                let run_dhard_chunk = |ch: usize| -> DHardChunkOut {
                    let s_lo = ch_bounds[ch];
                    let s_hi = ch_bounds[ch + 1];
                    let ch_low = U::from_u128(1 + (s_lo as u128) * (seg_len as u128));
                    let ch_high = if s_hi == total_segs {
                        u_lim
                    } else {
                        U::from_u128((s_hi as u128) * (seg_len as u128))
                    };
                    if ch_low > ch_high {
                        return DHardChunkOut {
                            active_d: 0,
                            local_sum: 0,
                            local_prev: Vec::new(),
                            local_mu: Vec::new(),
                        };
                    }

                    let mut active_d_chunk = 0u64;
                    for b in (8..=d_hard).rev() {
                        let bu = b as usize;
                        if m_lo_hard[bu] != 0 && u_max_hard[bu] >= ch_low {
                            active_d_chunk = b;
                            break;
                        }
                    }
                    if active_d_chunk < 8 {
                        if let Some(p) = prog {
                            if p.enabled() {
                                let done = segs_done.fetch_add(s_hi - s_lo, Ordering::Relaxed)
                                    + (s_hi - s_lo);
                                p.update(
                                    0.56 + 0.30 * (done as f64) / (total_segs as f64),
                                    "D_hard Sieve",
                                    false,
                                );
                            }
                        }
                        return DHardChunkOut {
                            active_d: 0,
                            local_sum: 0,
                            local_prev: Vec::new(),
                            local_mu: Vec::new(),
                        };
                    }

                    let ad = active_d_chunk as usize;
                    let k_ch_start = phi4(ch_low.to_u128() - 1);

                    let mut p_states = vec![
                        WheelPrimeState {
                            q48: 0,
                            next_off: 0,
                            a: 0,
                            t: 0,
                        };
                        ad
                    ];
                    for b in (presieve_b_lim + 1)..active_d_chunk {
                        let bu = b as usize;
                        let pb = pr_ptr[bu - 1] as u64;
                        let q_min = (ch_low.to_u128() - 1) / (pb as u128) + 1;
                        let j_lo = phi4(q_min - 1);
                        let q_q = j_lo / 48;
                        let t = (j_lo % 48) as u8;
                        let q_p = pb / 210;
                        let a_p = (PHI4_TAB[(pb - q_p * 210) as usize] - 1) as u8;
                        let k_first = 48u128
                            * ((pb as u128) * q_q
                                + (q_p as u128) * (WHEEL_210_RES[t as usize] as u128))
                            + (WHEEL_BASE_IDX[a_p as usize][t as usize] as u128);
                        p_states[bu] = WheelPrimeState {
                            q48: 48 * q_p,
                            next_off: k_first - k_ch_start,
                            a: a_p,
                            t,
                        };
                    }

                    let mut ptr = vec![[0usize; NUM_LPF_TIERS]; ad + 1];
                    let mut m_end_ch = vec![0u32; ad + 1];
                    let mut b_has_work = vec![false; ad + 1];

                    for b in 8..=active_d_chunk {
                        let bu = b as usize;
                        let m_lo = m_lo_hard[bu];
                        if m_lo == 0 {
                            continue;
                        }
                        let pb = pr_ptr[bu - 1] as u64;
                        let xp = x.div_u64(pb);

                        let hi_div = xp.div_self(ch_low).to_u128();
                        let m_hi_c = hi_div.min(m_hi_hard[bu] as u128) as u32;
                        let lo_div = xp.div_u128(ch_high.to_u128() + 1).to_u128() + 1;
                        let m_lo_c = m_lo.max(lo_div.min((z as u128) + 1) as u32);

                        if m_lo_c <= m_hi_c {
                            let ts = b_start_tier[bu] as usize;
                            let mut found_any = false;
                            for ti in ts..NUM_LPF_TIERS {
                                let tv = &tier_scan[ti];
                                if tv.is_empty() {
                                    continue;
                                }
                                let cnt = tv.partition_point(|e| e.n <= m_hi_c);
                                if cnt > 0 && tv[cnt - 1].n >= m_lo_c {
                                    ptr[bu][ti] = cnt;
                                    found_any = true;
                                }
                            }
                            if found_any {
                                m_end_ch[bu] = m_lo_c;
                                b_has_work[bu] = true;
                            }
                        }
                    }

                    let mut local_prev = vec![0u128; ad + 1];
                    let mut local_mu = vec![0i64; ad + 1];
                    let mut local_sum = 0i128;
                    let mut lin_sieve = LinearPopcntSieve::default();

                    for s in s_lo..s_hi {
                        let low = U::from_u128(1 + (s as u128) * (seg_len as u128));
                        let high = if s + 1 == total_segs {
                            u_lim
                        } else {
                            U::from_u128(((s + 1) as u128) * (seg_len as u128))
                        };
                        let k_start = phi4(low.to_u128() - 1);
                        let k_end_excl = phi4(high.to_u128());
                        let seg_w = (k_end_excl - k_start) as usize;

                        lin_sieve.reset_presieved_11_13_17(k_start, seg_w);

                        for b in 8..=active_d_chunk {
                            let bu = b as usize;
                            if b_has_work[bu] {
                                let pb = pr_ptr[bu - 1] as u64;
                                if high.to_u128() >= (pb as u128) * (pb as u128) {
                                    let xp = x.div_u64(pb);
                                    let m_e = m_end_ch[bu];
                                    let hi_lim = xp.div_u128(high.to_u128() + 1).to_u128() + 1;
                                    let n_min = m_e.max(hi_lim.min((z as u128) + 1) as u32);
                                    let ts = b_start_tier[bu] as usize;

                                    let mut any_q = false;
                                    for ti in ts..NUM_LPF_TIERS {
                                        let cnt = ptr[bu][ti];
                                        if cnt > 0 && tier_scan[ti][cnt - 1].n >= n_min {
                                            any_q = true;
                                            break;
                                        }
                                    }

                                    if any_q {
                                        lin_sieve.ensure_prefix();
                                        let pb_key = ((pb as u32) << 1) | 1;
                                        let prev_b = local_prev[bu];
                                        let mut mu_acc = 0i64;

                                        {
                                            let mut p_cnt = ptr[bu][ts];
                                            let tv = &tier_scan[ts];
                                            let tr = &tier_rec[ts];
                                            while p_cnt > 0 && tv[p_cnt - 1].n >= n_min {
                                                let idx = p_cnt - 1;
                                                let e = tv[idx];
                                                if e.lpf_mu > pb_key {
                                                    let pos = if U::IS_U64 {
                                                        let u = xp.fast_div(e.n as u64, tr[idx]);
                                                        (phi4_u64(u) - (k_start as u64)) as usize
                                                    } else {
                                                        (phi4(xp.div_u64(e.n as u64).to_u128()) - k_start)
                                                            as usize
                                                    };
                                                    let phi_val =
                                                        (prev_b + (lin_sieve.prefix_sum(pos) as u128)) as i128;
                                                    if (e.lpf_mu & 1) != 0 {
                                                        local_sum += phi_val;
                                                        mu_acc += 1;
                                                    } else {
                                                        local_sum -= phi_val;
                                                        mu_acc -= 1;
                                                    }
                                                }
                                                p_cnt -= 1;
                                            }
                                            ptr[bu][ts] = p_cnt;
                                        }

                                        for ti in (ts + 1)..NUM_LPF_TIERS {
                                            let mut p_cnt = ptr[bu][ti];
                                            let tv = &tier_scan[ti];
                                            let tr = &tier_rec[ti];
                                            while p_cnt > 0 && tv[p_cnt - 1].n >= n_min {
                                                let idx = p_cnt - 1;
                                                let e = tv[idx];
                                                let pos = if U::IS_U64 {
                                                    let u = xp.fast_div(e.n as u64, tr[idx]);
                                                    (phi4_u64(u) - (k_start as u64)) as usize
                                                } else {
                                                    (phi4(xp.div_u64(e.n as u64).to_u128()) - k_start)
                                                        as usize
                                                };
                                                let phi_val =
                                                    (prev_b + (lin_sieve.prefix_sum(pos) as u128)) as i128;
                                                if (e.lpf_mu & 1) != 0 {
                                                    local_sum += phi_val;
                                                    mu_acc += 1;
                                                } else {
                                                    local_sum -= phi_val;
                                                    mu_acc -= 1;
                                                }
                                                p_cnt -= 1;
                                            }
                                            ptr[bu][ti] = p_cnt;
                                        }
                                        local_mu[bu] += mu_acc;
                                    }
                                }
                            }

                            local_prev[bu] += lin_sieve.alive() as u128;

                            if b < active_d_chunk {
                                if b <= presieve_b_lim {
                                    lin_sieve.apply_pattern_and_rebuild(
                                        presieve.d_hard_pattern(b),
                                        k_start,
                                    );
                                } else {
                                    let st = &mut p_states[bu];
                                    if st.next_off >= (seg_w as u128) {
                                        st.next_off -= seg_w as u128;
                                    } else {
                                        let mut idx = st.next_off as usize;
                                        let mut t = st.t as usize;
                                        let step_add = &WHEEL_STEP_ADD[st.a as usize];
                                        if st.q48 == 0 {
                                            while idx < seg_w {
                                                lin_sieve.clear_bit(idx);
                                                idx += step_add[t] as usize;
                                                t += 1;
                                                if t == 48 {
                                                    t = 0;
                                                }
                                            }
                                            st.next_off = (idx - seg_w) as u128;
                                        } else {
                                            let q48 = st.q48;
                                            loop {
                                                lin_sieve.clear_bit(idx);
                                                let delta = q48 * (WHEEL_210_GAP[t] as u64)
                                                    + (step_add[t] as u64);
                                                t += 1;
                                                if t == 48 {
                                                    t = 0;
                                                }
                                                if delta >= ((seg_w - idx) as u64) {
                                                    st.next_off = (idx as u128) + (delta as u128)
                                                        - (seg_w as u128);
                                                    break;
                                                }
                                                idx += delta as usize;
                                            }
                                        }
                                        st.t = t as u8;
                                    }
                                }
                            }
                        }

                        if let Some(p) = prog {
                            if p.enabled() {
                                let done = segs_done.fetch_add(1, Ordering::Relaxed) + 1;
                                p.update(
                                    0.56 + 0.30 * (done as f64) / (total_segs as f64),
                                    "D_hard Sieve",
                                    false,
                                );
                            }
                        }
                    }

                    DHardChunkOut {
                        active_d: ad,
                        local_sum,
                        local_prev,
                        local_mu,
                    }
                };

                let chunk_outs: Vec<DHardChunkOut> = if num_chunks > 1 {
                    (0..num_chunks).into_par_iter().map(run_dhard_chunk).collect()
                } else {
                    (0..num_chunks).map(run_dhard_chunk).collect()
                };

                for co in &chunk_outs {
                    d_hard_sum += co.local_sum;
                }
                for b in 8..=(d_hard as usize) {
                    let mut running_phi = 0u128;
                    for co in &chunk_outs {
                        if b <= co.active_d {
                            let mu_w = co.local_mu[b];
                            if mu_w != 0 {
                                d_hard_sum += (running_phi as i128) * (mu_w as i128);
                            }
                            running_phi += co.local_prev[b];
                        }
                    }
                }
            }
        }
        drop(tier_scan);
        drop(tier_rec);
        drop(p_recip);

        let t_dh = Instant::now();
        if let Some(ref mut st) = timings {
            st.dhard_ms += t_dh.duration_since(t_c1).as_secs_f64() * 1000.0;
        }

        // Stage 7: Dual-Interval Bucket-Sieved Rayon Parallel P2(x, a)
        if let Some(p) = prog {
            p.update(0.86, "P2 Sweep", true);
        }
        let mut p2 = 0i128;
        if b_max > a {
            p2 -= (((b_max - a) as i128) * ((b_max + a - 1) as i128)) / 2;

            if s2 > y && s2_is_prime && x.div_u64(s2).to_u128() == (s2 as u128) {
                p2 += b_max as i128;
            }

            let start_p2 = U::from_u128((s2 as u128) + 1);
            let w_max = x.div_u64(y + 1);

            if start_p2 <= w_max {
                let p2_seg = cache.sieve_span;
                let n_segs =
                    ((w_max.to_u128() - start_p2.to_u128()) / (p2_seg as u128) + 1) as usize;
                let n_chunks = if par && n_segs >= 4 {
                    n_segs.min(nthreads * 4)
                } else {
                    1
                };
                let p2_done = AtomicUsize::new(0);
                const BUCKET_THRESH: u64 = 8192;

                let run_p2_chunk = |ch: usize| -> (u128, u64, i128) {
                    let s_lo = (ch * n_segs) / n_chunks;
                    let s_hi = ((ch + 1) * n_segs) / n_chunks;
                    let ch_ns = s_hi - s_lo;
                    let ch_low =
                        U::from_u128(start_p2.to_u128() + (s_lo as u128) * (p2_seg as u128));
                    let ch_high = if s_hi == n_segs {
                        w_max
                    } else {
                        U::from_u128(start_p2.to_u128() + (s_hi as u128) * (p2_seg as u128) - 1)
                    };
                    if ch_low > ch_high || ch_ns == 0 {
                        return (0, 0, 0);
                    }

                    let p_lo = (y + 1).max(x.div_u128(ch_high.to_u128() + 1).to_u64() + 1);
                    let p_hi = s2.min(x.div_self(ch_low).to_u64());

                    let mut dual_primes = Vec::new();
                    if p_lo <= p_hi {
                        if p_hi <= z {
                            let idx_s = pi_tab.pi(p_lo - 1) as usize;
                            let idx_e = pi_tab.pi(p_hi) as usize;
                            dual_primes.reserve(idx_e - idx_s);
                            for &pv in &pr_ptr[idx_s..idx_e] {
                                dual_primes.push(pv as u64);
                            }
                        } else {
                            let dp128 = wheel210_sieve_segment(p_lo as u128, p_hi as u128, pr_ptr);
                            dual_primes.reserve(dp128.len());
                            for v in dp128 {
                                dual_primes.push(v as u64);
                            }
                        }
                    }

                    let k_ch_0 = phi4(ch_low.to_u128() - 1);
                    let limit_p2 = isqrt(ch_high.to_u128());

                    #[derive(Clone, Copy)]
                    struct BucketItem {
                        st_idx: u32,
                        off: u32,
                    }
                    #[derive(Clone, Copy)]
                    struct LargePrimeMeta {
                        q48: u64,
                        a: u8,
                        t: u8,
                    }

                    let use_buckets = ch_ns >= 4 && limit_p2 > BUCKET_THRESH;
                    let mut small_states = Vec::with_capacity(
                        pi_tab.pi(limit_p2.min(if use_buckets {
                            BUCKET_THRESH
                        } else {
                            limit_p2
                        })) as usize,
                    );
                    let mut large_meta: Vec<LargePrimeMeta> = Vec::new();
                    let mut buckets: Vec<Vec<BucketItem>> = if use_buckets {
                        vec![Vec::new(); ch_ns]
                    } else {
                        Vec::new()
                    };

                    let mut seg_sizes = vec![0u32; ch_ns];
                    let mut seg_bit_prefix = vec![0u64; ch_ns + 1];
                    for ls in 0..ch_ns {
                        let low_s = start_p2.to_u128() + ((s_lo + ls) as u128) * (p2_seg as u128);
                        let high_s = if s_lo + ls + 1 == n_segs {
                            w_max.to_u128()
                        } else {
                            start_p2.to_u128() + ((s_lo + ls + 1) as u128) * (p2_seg as u128) - 1
                        };
                        let sz_s = (phi4(high_s) - phi4(low_s - 1)) as u32;
                        seg_sizes[ls] = sz_s;
                        seg_bit_prefix[ls + 1] = seg_bit_prefix[ls] + (sz_s as u64);
                    }
                    let ch_total_bits = seg_bit_prefix[ch_ns];

                    for &p32 in pr_ptr {
                        let p = p32 as u64;
                        if p <= Wheel210Presieve::FULL_PRESIEVE_MAX_P {
                            continue;
                        }
                        if p > limit_p2 {
                            break;
                        }
                        let p128 = p as u128;
                        let mut q_min = (ch_low.to_u128() - 1) / p128 + 1;
                        if q_min < p128 {
                            q_min = p128;
                        }
                        if q_min > ch_high.to_u128() / p128 {
                            continue;
                        }

                        let j_lo = phi4(q_min - 1);
                        let q_q = j_lo / 48;
                        let t = (j_lo % 48) as u8;
                        let q_p = p / 210;
                        let a_p = (PHI4_TAB[(p - q_p * 210) as usize] - 1) as u8;
                        let k_first = 48u128
                            * (p128 * q_q
                                + (q_p as u128) * (WHEEL_210_RES[t as usize] as u128))
                            + (WHEEL_BASE_IDX[a_p as usize][t as usize] as u128);
                        if k_first < k_ch_0 {
                            continue;
                        }
                        let rel_off = k_first - k_ch_0;
                        if rel_off >= (ch_total_bits as u128) {
                            continue;
                        }

                        if !use_buckets || p <= BUCKET_THRESH {
                            small_states.push(WheelPrimeState {
                                q48: 48 * q_p,
                                next_off: rel_off,
                                a: a_p,
                                t,
                            });
                        } else {
                            let rel64 = rel_off as u64;
                            let ls = seg_bit_prefix.partition_point(|&v| v <= rel64) - 1;
                            let st_id = large_meta.len() as u32;
                            large_meta.push(LargePrimeMeta {
                                q48: 48 * q_p,
                                a: a_p,
                                t,
                            });
                            buckets[ls].push(BucketItem {
                                st_idx: st_id,
                                off: (rel64 - seg_bit_prefix[ls]) as u32,
                            });
                        }
                    }

                    let mut local_pi = 0u128;
                    let mut q_cnt = 0u64;
                    let mut local_p2 = 0i128;
                    let mut dp_cnt = dual_primes.len();
                    let mut seg_bits = Vec::new();

                    for ls in 0..ch_ns {
                        let s = s_lo + ls;
                        let low = start_p2.to_u128() + (s as u128) * (p2_seg as u128);
                        let high = if s + 1 == n_segs {
                            w_max.to_u128()
                        } else {
                            start_p2.to_u128() + ((s + 1) as u128) * (p2_seg as u128) - 1
                        };
                        let k_start = phi4(low - 1);
                        let size = seg_sizes[ls] as usize;

                        if size > 0 {
                            presieve.fill_presieve_11_to_29(k_start, size, &mut seg_bits);
                            Wheel210Presieve::restore_small_presieved_primes(
                                low,
                                high,
                                k_start,
                                &mut seg_bits,
                            );

                            for st in &mut small_states {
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
                                    st.next_off = (idx - size) as u128;
                                } else {
                                    let q48 = st.q48;
                                    loop {
                                        seg_bits[idx >> 6] &= !(1u64 << (idx & 63));
                                        let delta = q48 * (WHEEL_210_GAP[t] as u64)
                                            + (step_add[t] as u64);
                                        t += 1;
                                        if t == 48 {
                                            t = 0;
                                        }
                                        if delta >= ((size - idx) as u64) {
                                            st.next_off =
                                                (idx as u128) + (delta as u128) - (size as u128);
                                            break;
                                        }
                                        idx += delta as usize;
                                    }
                                }
                                st.t = t as u8;
                            }

                            if use_buckets {
                                let cur_bucket = std::mem::take(&mut buckets[ls]);
                                for bi in cur_bucket {
                                    let lm = &mut large_meta[bi.st_idx as usize];
                                    let mut idx = bi.off as usize;
                                    let mut t = lm.t as usize;
                                    let q48 = lm.q48;
                                    let step_add = &WHEEL_STEP_ADD[lm.a as usize];
                                    let carry: u64;
                                    loop {
                                        seg_bits[idx >> 6] &= !(1u64 << (idx & 63));
                                        let delta = q48 * (WHEEL_210_GAP[t] as u64)
                                            + (step_add[t] as u64);
                                        t += 1;
                                        if t == 48 {
                                            t = 0;
                                        }
                                        if delta >= ((size - idx) as u64) {
                                            carry = (idx as u64) + delta - (size as u64);
                                            break;
                                        }
                                        idx += delta as usize;
                                    }
                                    lm.t = t as u8;
                                    let next_abs = seg_bit_prefix[ls + 1] + carry;
                                    if next_abs < ch_total_bits {
                                        let mut nls = ls + 1;
                                        if next_abs >= seg_bit_prefix[nls + 1] {
                                            nls = seg_bit_prefix
                                                .partition_point(|&v| v <= next_abs)
                                                - 1;
                                        }
                                        buckets[nls].push(BucketItem {
                                            st_idx: bi.st_idx,
                                            off: (next_abs - seg_bit_prefix[nls]) as u32,
                                        });
                                    }
                                }
                            }
                        }

                        let mut scanned = 0usize;
                        while dp_cnt > 0 {
                            let w = x.div_u64(dual_primes[dp_cnt - 1]).to_u128();
                            if w > high {
                                break;
                            }
                            let target = (phi4(w) - k_start) as usize;
                            local_pi += count_bits_range(&seg_bits, scanned, target) as u128;
                            scanned = target;
                            local_p2 += local_pi as i128;
                            q_cnt += 1;
                            dp_cnt -= 1;
                        }
                        local_pi += count_bits_range(&seg_bits, scanned, size) as u128;

                        if let Some(p) = prog {
                            if p.enabled() {
                                let done = p2_done.fetch_add(1, Ordering::Relaxed) + 1;
                                p.update(
                                    0.86 + 0.11 * (done as f64) / (n_segs as f64),
                                    "P2 Sweep",
                                    false,
                                );
                            }
                        }
                    }

                    (local_pi, q_cnt, local_p2)
                };

                let p2_res: Vec<(u128, u64, i128)> = if n_chunks > 1 {
                    (0..n_chunks).into_par_iter().map(run_p2_chunk).collect()
                } else {
                    (0..n_chunks).map(run_p2_chunk).collect()
                };

                let mut running_pi = b_max as u128;
                for (pr_cnt, q_cnt, loc_p2) in p2_res {
                    p2 += (running_pi as i128) * (q_cnt as i128) + loc_p2;
                    running_pi += pr_cnt;
                }
            }
        }
        let t_p2 = Instant::now();
        if let Some(ref mut st) = timings {
            st.p2_ms += t_p2.duration_since(t_dh).as_secs_f64() * 1000.0;
        }

        let phi_xa = phi0 + s1 + c2 + c1 + d_tiny_sum + d_hard_sum;
        (phi_xa + (a as i128) - 1 - p2) as u128
    }
}

pub fn pi_gourdon_dr(x: u128, mut timings: Option<&mut StageTimings>, quiet: bool) -> u128 {
    let t_all0 = Instant::now();
    if let Some(ref mut st) = timings {
        **st = StageTimings::default();
    }
    if x < 2 {
        return 0;
    }

    let need_timings = timings.is_some();
    let (res, st_out) = run_in_pool(|| {
        let mut local_st = StageTimings::default();
        let prog =
            ProgressReporter::new(should_enable_progress(x >= 1_000_000_000_000, quiet), "pi(x)");
        let ctx = GourdonDRContext::new(
            x,
            if need_timings { Some(&mut local_st) } else { None },
            Some(&prog),
        );
        let r = ctx.pi(
            x,
            0,
            0,
            if need_timings { Some(&mut local_st) } else { None },
            Some(&prog),
        );
        prog.finish("Complete");
        (r, local_st)
    });

    if let Some(st) = timings {
        *st = st_out;
        st.total_ms = t_all0.elapsed().as_secs_f64() * 1000.0;
    }
    res
}

pub fn h_fast(n: u128, mut timings: Option<&mut StageTimings>, quiet: bool) -> Result<u128, String> {
    let t_all0 = Instant::now();
    if let Some(ref mut st) = timings {
        **st = StageTimings::default();
    }
    if n < 1 {
        return Err("Input n must be a positive integer (n >= 1).".to_string());
    }

    const SMALL: [u128; 5] = [2, 3, 5, 7, 11];
    if n <= 5 {
        if let Some(st) = timings {
            st.total_ms = t_all0.elapsed().as_secs_f64() * 1000.0;
        }
        return Ok(SMALL[(n - 1) as usize]);
    }

    if n <= 10_000 {
        let p = wheel210_segmented_nth_prime(n)?;
        if let Some(st) = timings {
            let ms = t_all0.elapsed().as_secs_f64() * 1000.0;
            st.local_ms = ms;
            st.total_ms = ms;
        }
        return Ok(p);
    }

    let need_timings = timings.is_some();
    let (res, st_out) = run_in_pool(|| -> Result<(u128, StageTimings), String> {
        let mut local_st = StageTimings::default();
        let prog =
            ProgressReporter::new(should_enable_progress(n >= 100_000_000_000, quiet), "H_Fast");

        let (mut l, mut u) = rosser_schoenfeld_bracket(n)?;
        let mut x0 = riemann_r_inv_estimate(n, l, u);

        let ctx = GourdonDRContext::new(
            u,
            if need_timings { Some(&mut local_st) } else { None },
            Some(&prog),
        );

        let mut c0 = ctx.pi(
            x0,
            0,
            0,
            if need_timings { Some(&mut local_st) } else { None },
            Some(&prog),
        );
        let delta_cap = 262_144u128.max(4u128 * (isqrt(u) as u128));

        let mut secant_tries = 0;
        loop {
            let abs_diff = n.abs_diff(c0);
            let lx0 = ln_fixed(x0) as u64;
            let est_dist = mul_div_u128(abs_diff, lx0, FP_SCALE_U64);
            if est_dist <= delta_cap {
                break;
            }

            if c0 < n {
                l = x0 + 1;
            } else {
                u = x0;
            }
            if u <= l || u - l <= delta_cap {
                break;
            }

            if secant_tries < 2 {
                secant_tries += 1;
                let mut cand = l + ((u - l) >> 1);
                if n > c0 {
                    let step = mul_div_u128(n - c0, lx0, FP_SCALE_U64);
                    if step < u - x0 && x0 + step > l {
                        cand = x0 + step;
                    }
                } else {
                    let step = mul_div_u128(c0 - n, lx0, FP_SCALE_U64);
                    if step < x0 - l && x0 - step < u {
                        cand = x0 - step;
                    }
                }
                x0 = cand;
            } else {
                x0 = l + ((u - l) >> 1);
            }
            c0 = ctx.pi(
                x0,
                0,
                0,
                if need_timings { Some(&mut local_st) } else { None },
                None,
            );
        }

        let t_loc0 = Instant::now();
        prog.update(0.97, "Local Sieve", true);

        let cache_span = get_cache_config().sieve_span;
        let abs_rem = n.abs_diff(c0);
        let lx0_est = ln_fixed(x0) as u64;
        let est_span = mul_div_u128(abs_rem + 16, lx0_est, FP_SCALE_U64);
        let nthreads = get_num_threads();
        let par = nthreads > 1;
        let min_amort = cache_span.max(isqrt(u) / (nthreads.max(1) as u64));
        let block_size = if est_span <= (min_amort as u128) {
            cache_span.max((est_span + 65_536) as u64)
        } else {
            min_amort.max(
                ((est_span / (nthreads.max(1) as u128) + 65_536)
                    .min(8u128 * (cache_span as u128))) as u64,
            )
        } as u128;

        let batch_cap = if par && est_span > block_size {
            nthreads
        } else {
            1
        };

        let mut found_prime = 0u128;

        if c0 < n {
            let mut cnt = c0;
            let mut low = x0 + 1;
            while low <= u && found_prime == 0 {
                let mut bounds = Vec::with_capacity(batch_cap);
                let mut cur = low;
                while bounds.len() < batch_cap && cur <= u {
                    let hi = if u - cur < block_size {
                        u
                    } else {
                        cur + block_size - 1
                    };
                    bounds.push((cur, hi));
                    if hi == u {
                        break;
                    }
                    cur = hi + 1;
                }
                let segs: Vec<Vec<u128>> = if bounds.len() == 1 {
                    vec![wheel210_sieve_segment_full(
                        bounds[0].0,
                        bounds[0].1,
                        &ctx.base_primes,
                        par,
                    )]
                } else {
                    bounds
                        .par_iter()
                        .map(|&(lo, hi)| wheel210_sieve_segment_full(lo, hi, &ctx.base_primes, false))
                        .collect()
                };
                for seg in &segs {
                    let sz = seg.len() as u128;
                    if cnt + sz < n {
                        cnt += sz;
                    } else {
                        found_prime = seg[(n - cnt - 1) as usize];
                        break;
                    }
                }
                let last_hi = bounds.last().unwrap().1;
                if found_prime != 0 || last_hi == u {
                    break;
                }
                low = last_hi + 1;
            }
        } else {
            let mut cnt = c0;
            let mut high = x0;
            while found_prime == 0 {
                let mut bounds = Vec::with_capacity(batch_cap);
                let mut cur = high;
                while bounds.len() < batch_cap {
                    let lo = if cur <= l || cur - l < block_size {
                        l
                    } else {
                        cur - block_size + 1
                    };
                    bounds.push((lo, cur));
                    if lo == l {
                        break;
                    }
                    cur = lo - 1;
                }
                let segs: Vec<Vec<u128>> = if bounds.len() == 1 {
                    vec![wheel210_sieve_segment_full(
                        bounds[0].0,
                        bounds[0].1,
                        &ctx.base_primes,
                        par,
                    )]
                } else {
                    bounds
                        .par_iter()
                        .map(|&(lo, hi)| wheel210_sieve_segment_full(lo, hi, &ctx.base_primes, false))
                        .collect()
                };
                for seg in &segs {
                    let sz = seg.len() as u128;
                    if cnt >= n + sz {
                        cnt -= sz;
                    } else {
                        let back_off = (cnt - n) as usize;
                        found_prime = seg[seg.len() - 1 - back_off];
                        break;
                    }
                }
                let last_lo = bounds.last().unwrap().0;
                if found_prime != 0 || last_lo == l {
                    break;
                }
                high = last_lo - 1;
            }
        }

        if found_prime == 0 {
            return Err("Prime not found within guaranteed bracket.".to_string());
        }

        local_st.local_ms = t_loc0.elapsed().as_secs_f64() * 1000.0;
        prog.finish("Complete");
        Ok((found_prime, local_st))
    })?;

    if let Some(st) = timings {
        *st = st_out;
        st.total_ms = t_all0.elapsed().as_secs_f64() * 1000.0;
    }
    Ok(res)
}
