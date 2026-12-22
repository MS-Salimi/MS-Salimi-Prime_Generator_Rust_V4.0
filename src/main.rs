/*
 * =============================================================================
 * Prime Generator (H_Fast v4.0) - Interactive Console & CLI Entry Point
 * =============================================================================
 *
 * Purpose of Design and Execution:
 *   Standalone, zero-DLL native Rust application implementing the complete
 *   128-bit pure-integer O(x^(1/3) log^2 x) Gourdon / Deleglise-Rivat prime
 *   engine (H_Fast v4.0) with automatic runtime SIMD dispatch (AVX-512VPOPCNTDQ
 *   -> AVX2 -> Portable Scalar) and Rayon work-stealing multithreading.
 *   Developer: MS_Salimi | Product: Prime Generator | Version: 4.0.0 | Date: 2026-12-22
 *
 * Required Inputs:
 *   1. Interactive Mode (default when launched without command-line arguments):
 *      Displays a 9-option menu prompting the user for:
 *        - [1] Prime index n >= 1 to compute exact p_n = H_Fast(n).
 *        - [2] Start and end indices (1 <= start <= end) to generate prime
 *              ranges [p_start .. p_end] with automatic file export (.csv,
 *              .txt, or lossless compressed .bin) when count > 100 primes.
 *        - [3] Upper bound x >= 0 to compute exact pi(x).
 *        - [4] Path to inspect, verify FNV-1a checksum, or decode a .bin archive.
 *        - [5] Comparative multi-thread scaling benchmark (10^8 .. 10^k).
 *        - [6] Built-in comprehensive self-verification suite (up to n = 10^12).
 *        - [7] Runtime settings (Rayon threads, progress bar, stage breakdown).
 *        - [8] System hardware & build telemetry (SIMD ISA, Rayon, L1/L2 cache).
 *        - [9] Exit the application.
 *      Supported 128-bit pure-integer formats:
 *        1000000 | 1_000_000 | 1,000,000 | 10^12 | 1e10 | 2.5e9
 *
 *   2. Command-Line Mode (for automation, CI, and scripting):
 *        Prime_Generator.exe --test | --test-fast | --sys-info | --help
 *        Prime_Generator.exe --bench [--bench-scale 12] [--bench-threads 1,2,4]
 *                            [--bench-csv report.csv]
 *        Prime_Generator.exe <n1> [n2 ...] [--breakdown] [--progress|--no-progress]
 *        Prime_Generator.exe <start>..<end> [-o file.csv|file.txt|file.bin] [--format bin]
 *        Prime_Generator.exe --range <start> <end> [-o file] [-q]
 *        Prime_Generator.exe --pi <x> [--breakdown]
 *        Prime_Generator.exe --inspect <archive.bin>
 *        Prime_Generator.exe --decode <archive.bin> <out.csv|out.txt>
 *        Prime_Generator.exe -t, --threads <T> ...
 *
 * Produced Outputs:
 *   - Interactive console output with exact results, wall-clock duration,
 *     throughput (primes/s), active Rayon thread count, active runtime SIMD
 *     backend, peak resident memory (Peak RSS), live stderr progress bar, and
 *     optional 9-stage timing breakdown.
 *   - Automatic or explicit .csv, .txt, or HFPR v1 compressed .bin files for
 *     prime ranges (> 100 primes saved automatically with 5-head/5-tail preview).
 * =============================================================================
 */

use std::env;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::process;
use std::time::Instant;

use rayon::prelude::*;

use prime_generator::archive::{inspect_or_decode_binary_archive, BinaryPrimeWriter};
use prime_generator::gourdon::{
    compute_gourdon_yz, get_num_threads, get_progress_mode, get_show_breakdown, h_fast,
    hw_thread_count, pi_gourdon_dr, print_stage_breakdown, run_in_pool, set_num_threads,
    set_progress_mode, set_show_breakdown, should_enable_progress, GourdonDRContext, ProgressMode,
    ProgressReporter, StageTimings,
};
use prime_generator::math128::{
    icbrt, iroot4, isqrt, parse_thread_list, parse_u128_expr, pow10_u128_checked,
    rosser_schoenfeld_bracket,
};
use prime_generator::sieve::{wheel210_sieve_segment_full, wheel210_sieve_up_to};
use prime_generator::simd::{get_odd_presieve, get_simd_backend, get_wheel210_presieve};
use prime_generator::wheel::{get_cache_config, get_flat_phi};
use prime_generator::{
    format_duration, format_memory, get_peak_rss_kb, APP_BUILD_DATE, APP_DEVELOPER, APP_NAME,
    APP_VERSION, INTERACTIVE_DISPLAY_LIMIT,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExportFormat {
    Auto,
    Csv,
    Txt,
    Bin,
}

fn parse_export_format(s: &str) -> Result<ExportFormat, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "csv" => Ok(ExportFormat::Csv),
        "txt" | "text" => Ok(ExportFormat::Txt),
        "bin" | "binary" => Ok(ExportFormat::Bin),
        other => Err(format!(
            "Unsupported format '{}'. Expected: csv, txt, or bin.",
            other
        )),
    }
}

fn detect_format_from_path(path: &str, explicit_fmt: ExportFormat) -> ExportFormat {
    if explicit_fmt != ExportFormat::Auto {
        return explicit_fmt;
    }
    let low = path.to_ascii_lowercase();
    if low.ends_with(".bin") {
        ExportFormat::Bin
    } else if low.ends_with(".txt") {
        ExportFormat::Txt
    } else {
        ExportFormat::Csv
    }
}

fn default_ext_for_format(fmt: ExportFormat) -> &'static str {
    match fmt {
        ExportFormat::Bin => ".bin",
        ExportFormat::Txt => ".txt",
        ExportFormat::Csv | ExportFormat::Auto => ".csv",
    }
}

fn print_sys_info() {
    let cfg = get_cache_config();
    let d_kb = (cfg.d_hard_wheels as f64) * 9.75 / 1024.0;
    let p_kb = (cfg.p2_wheels as f64) * 6.0 / 1024.0;
    println!("------------------------------------------------------------");
    println!(
        "Product         : {} v{} (Build {} | Developer: {})",
        APP_NAME, APP_VERSION, APP_BUILD_DATE, APP_DEVELOPER
    );
    println!(
        "Rayon Threads   : Enabled (active={}, max_hw={})",
        get_num_threads(),
        hw_thread_count()
    );
    println!("SIMD Backend    : {}", get_simd_backend().description());
    println!("Architecture    : Rust O(x^(1/3) log^2 x) | Zero-Div Odd C2 | 8-Tier D_hard | Bucket P2");
    println!("Memory Layout   : z-Bounded CompactPiTable | u32 base_primes | Wheel-30 FactorTable");
    println!("Estimator       : Pure-Integer Inverse Riemann R^{{-1}}(n) (Zero Float)");
    println!("Presieve Primes : {{11..29}} (W210) | {{3..29}} (Odd C2) | {{11..53}} (D_hard)");
    println!(
        "Cache Detection : {}",
        if cfg.detected {
            "Runtime hardware query"
        } else {
            "Architectural default"
        }
    );
    println!(
        "L1d / L2 Cache  : {} KB / {} KB",
        cfg.l1d_bytes / 1024,
        cfg.l2_bytes / 1024
    );
    println!(
        "D_hard Segment  : {} wheels ({} ints | ~{:.1} KB working set)",
        cfg.d_hard_wheels,
        cfg.d_hard_wheels * 210,
        d_kb
    );
    println!(
        "P2 / Sieve Seg  : {} wheels ({} ints | ~{:.1} KB bitset)",
        cfg.p2_wheels, cfg.sieve_span, p_kb
    );
    println!("Progress Bar    : {}", get_progress_mode().as_str());
    println!(
        "Stage Breakdown : {}",
        if get_show_breakdown() { "ON" } else { "OFF" }
    );
    println!("------------------------------------------------------------");
}

fn run_prime_range(
    n_start: u128,
    n_end: u128,
    quiet: bool,
    mut output_file: String,
    explicit_fmt: ExportFormat,
) -> Result<(), String> {
    if n_start < 1 || n_end < n_start {
        return Err("Range must satisfy 1 <= start <= end.".to_string());
    }

    let count = n_end - n_start + 1;
    let large_output = count > INTERACTIVE_DISPLAY_LIMIT;

    if large_output && output_file.is_empty() && !quiet {
        let ext = default_ext_for_format(if explicit_fmt == ExportFormat::Auto {
            ExportFormat::Csv
        } else {
            explicit_fmt
        });
        output_file = format!("primes_{}_to_{}{}", n_start, n_end, ext);
    }

    let write_to_file = !output_file.is_empty();
    let fmt = if write_to_file {
        detect_format_from_path(&output_file, explicit_fmt)
    } else {
        ExportFormat::Csv
    };

    let mut txt_writer: Option<BufWriter<File>> = None;
    let mut bin_writer: Option<BinaryPrimeWriter> = None;

    if write_to_file {
        if fmt == ExportFormat::Bin {
            bin_writer = Some(BinaryPrimeWriter::create(&output_file, n_start, n_end)?);
        } else {
            let f = File::create(&output_file)
                .map_err(|e| format!("Failed to open output file {}: {}", output_file, e))?;
            let mut bw = BufWriter::with_capacity(65_536, f);
            if fmt == ExportFormat::Csv {
                writeln!(bw, "index,prime").map_err(|e| format!("Write error: {}", e))?;
            }
            txt_writer = Some(bw);
        }
    }

    let prog = ProgressReporter::new(should_enable_progress(count >= 200_000, quiet), "Range");
    let t0 = Instant::now();
    prog.update(0.01, "Locating p0", true);
    let p_first = h_fast(n_start, None, true)?;
    let mut p_last = p_first;

    let mut head_preview: Vec<(u128, u128)> = Vec::with_capacity(5);
    let mut tail_preview: Vec<(u128, u128)> = Vec::with_capacity(5);

    let mut emit_prime = |idx: u128, p: u128| -> Result<(), String> {
        if write_to_file {
            if let Some(ref mut bw) = bin_writer {
                bw.write_prime(p)?;
            } else if let Some(ref mut tw) = txt_writer {
                if fmt == ExportFormat::Csv {
                    writeln!(tw, "{},{}", idx, p).map_err(|e| format!("Write error: {}", e))?;
                } else {
                    writeln!(tw, "p({}) = {}", idx, p)
                        .map_err(|e| format!("Write error: {}", e))?;
                }
            }
        }
        if !quiet && !large_output {
            println!("p({}) = {}", idx, p);
        } else if !quiet && large_output {
            if head_preview.len() < 5 {
                head_preview.push((idx, p));
            }
            if count - (idx - n_start) <= 5 {
                tail_preview.push((idx, p));
            }
        }
        Ok(())
    };

    emit_prime(n_start, p_first)?;

    if n_end > n_start {
        let upper = if n_end > 5 {
            rosser_schoenfeld_bracket(n_end)?.1
        } else {
            11
        };

        let rng_root = isqrt(upper);
        let rng_bp_lim = rng_root.min(compute_gourdon_yz(upper, 0, 0).1.max(65_536));
        let nthreads = get_num_threads();
        let par = nthreads > 1;
        let base_primes = run_in_pool(|| wheel210_sieve_up_to(rng_bp_lim, par));
        let block_size = get_cache_config().sieve_span.max(rng_bp_lim) as u128;

        let batch_blocks = if par && count >= 10_000 { nthreads } else { 1 };
        let mut cnt = n_start;
        let mut low = p_first + 1;

        while cnt < n_end && low <= upper {
            let mut bounds = Vec::with_capacity(batch_blocks);
            let mut cur = low;
            while bounds.len() < batch_blocks && cur <= upper {
                let hi = if upper - cur < block_size {
                    upper
                } else {
                    cur + block_size - 1
                };
                bounds.push((cur, hi));
                if hi == upper {
                    break;
                }
                cur = hi + 1;
            }

            let segs: Vec<Vec<u128>> = if bounds.len() == 1 {
                run_in_pool(|| {
                    vec![wheel210_sieve_segment_full(
                        bounds[0].0,
                        bounds[0].1,
                        &base_primes,
                        par,
                    )]
                })
            } else {
                run_in_pool(|| {
                    bounds
                        .par_iter()
                        .map(|&(lo, hi)| wheel210_sieve_segment_full(lo, hi, &base_primes, false))
                        .collect()
                })
            };

            for seg in &segs {
                for &p in seg {
                    cnt += 1;
                    p_last = p;
                    emit_prime(cnt, p)?;
                    if cnt == n_end {
                        break;
                    }
                }
                if cnt == n_end {
                    break;
                }
            }

            if prog.enabled() {
                let frac = ((cnt - n_start + 1) as f64) / (count as f64);
                prog.update(frac, "Sieving", false);
            }

            let last_hi = bounds.last().unwrap().1;
            if last_hi == upper {
                break;
            }
            low = last_hi + 1;
        }
    }

    let mut saved_bytes = 0u64;
    if write_to_file {
        if let Some(bw) = bin_writer {
            saved_bytes = bw.finish()?;
        } else if let Some(mut tw) = txt_writer {
            tw.flush().map_err(|e| format!("Flush error: {}", e))?;
            if let Ok(meta) = std::fs::metadata(&output_file) {
                saved_bytes = meta.len();
            }
        }
    }

    prog.finish("Complete");
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let rate = if dt_ms > 0.0 {
        (count as f64) * 1000.0 / dt_ms
    } else {
        0.0
    };

    if !quiet && large_output {
        println!(
            "\nOutput exceeds interactive display threshold ({} primes). Preview of first and last entries:",
            INTERACTIVE_DISPLAY_LIMIT
        );
        for &(idx, p) in &head_preview {
            println!("  p({}) = {}", idx, p);
        }
        println!("  ...");
        for &(idx, p) in &tail_preview {
            println!("  p({}) = {}", idx, p);
        }
    }

    println!("------------------------------------------------------------");
    println!("Range    : [{}, {}] ({} primes)", n_start, n_end, count);
    println!("First    : p({}) = {}", n_start, p_first);
    println!("Last     : p({}) = {}", n_end, p_last);
    if write_to_file {
        let fmt_name = match fmt {
            ExportFormat::Bin => "Binary (Delta-ULEB128)",
            ExportFormat::Csv | ExportFormat::Auto => "CSV",
            ExportFormat::Txt => "Plain Text",
        };
        let bpp = (saved_bytes as f64) / (count as f64);
        println!(
            "Saved To : {} [{} | {} bytes | {:.2} bytes/prime]",
            output_file, fmt_name, saved_bytes, bpp
        );
    }
    println!("Threads  : {}", get_num_threads());
    println!("Time     : {}  ({:.0} primes/s)", format_duration(dt_ms), rate);
    println!("Peak RSS : {}", format_memory(get_peak_rss_kb()));
    println!("------------------------------------------------------------");
    Ok(())
}

fn run_comparative_benchmark(
    max_exp: u32,
    mut thread_counts: Vec<usize>,
    csv_export_path: &str,
) -> Result<(), String> {
    if !(8..=13).contains(&max_exp) {
        return Err("Benchmark max exponent must be between 8 (10^8) and 13 (10^13).".to_string());
    }
    let saved_threads = get_num_threads();
    if thread_counts.is_empty() {
        thread_counts.push(1);
        let hw = hw_thread_count();
        for cand in [2usize, 4, 8, 16] {
            if cand <= hw {
                thread_counts.push(cand);
            }
        }
        if hw > 1 && !thread_counts.contains(&hw) {
            thread_counts.push(hw);
        }
    }

    print_sys_info();
    println!(
        "Running Comparative Multi-Thread Benchmark (10^8 .. 10^{})...\n",
        max_exp
    );

    struct BenchRow {
        exp: u32,
        n: u128,
        p_n: u128,
        threads: usize,
        timings: StageTimings,
        speedup: f64,
        efficiency_pct: f64,
    }
    let mut all_rows: Vec<BenchRow> = Vec::new();

    print!("{:<8}{:>18}", "Scale", "p_n");
    for &t in &thread_counts {
        print!("{:>12}", format!("{}T (ms)", t));
    }
    println!("{:>12}", "Speedup");
    println!("{}", "-".repeat(38 + 12 * thread_counts.len()));

    let mut last_best_timings = StageTimings::default();
    let mut last_best_threads = 1usize;

    for exp in 8..=max_exp {
        let n_val = pow10_u128_checked(exp)?;
        let mut base_1t_ms = 0.0;
        let mut best_ms = f64::INFINITY;
        let mut p_ref = 0u128;
        let mut times_for_scale = Vec::with_capacity(thread_counts.len());

        for (ti, &t) in thread_counts.iter().enumerate() {
            set_num_threads(t);
            let mut st = StageTimings::default();
            let p_val = h_fast(n_val, Some(&mut st), true)?;
            if p_ref == 0 {
                p_ref = p_val;
            }
            if p_val != p_ref {
                set_num_threads(saved_threads);
                return Err(format!("Benchmark thread mismatch at n=10^{}", exp));
            }
            if ti == 0 {
                base_1t_ms = st.total_ms;
            }
            let sp = if st.total_ms > 0.0 {
                base_1t_ms / st.total_ms
            } else {
                1.0
            };
            let eff = (sp / (t as f64)) * 100.0;
            times_for_scale.push(st.total_ms);
            if st.total_ms < best_ms {
                best_ms = st.total_ms;
                if exp == max_exp {
                    last_best_timings = st.clone();
                    last_best_threads = t;
                }
            }
            all_rows.push(BenchRow {
                exp,
                n: n_val,
                p_n: p_val,
                threads: t,
                timings: st,
                speedup: sp,
                efficiency_pct: eff,
            });
        }

        let max_sp = if best_ms > 0.0 {
            base_1t_ms / best_ms
        } else {
            1.0
        };
        print!("{:<8}{:>18}", format!("10^{}", exp), p_ref);
        for ms in times_for_scale {
            print!("{:>12.2}", ms);
        }
        println!("{:>11.2}x", max_sp);
    }

    set_num_threads(saved_threads);

    println!(
        "\nDetailed Stage Breakdown at n = 10^{} (best configuration: {} thread(s)):",
        max_exp, last_best_threads
    );
    print_stage_breakdown(&last_best_timings);
    println!("  Peak RSS: {}", format_memory(get_peak_rss_kb()));

    if !csv_export_path.is_empty() {
        let f = File::create(csv_export_path)
            .map_err(|e| format!("Failed to open benchmark CSV {}: {}", csv_export_path, e))?;
        let mut bw = BufWriter::new(f);
        writeln!(
            bw,
            "scale,n,p_n,threads,total_ms,speedup,efficiency_pct,init_ms,mu_ms,phi0_ms,c2_ms,dtiny_ms,c1_ms,dhard_ms,p2_ms,local_ms,y,z"
        )
        .map_err(|e| format!("Write error: {}", e))?;
        for r in &all_rows {
            writeln!(
                bw,
                "10^{},{},{},{},{:.3},{:.3},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{}",
                r.exp,
                r.n,
                r.p_n,
                r.threads,
                r.timings.total_ms,
                r.speedup,
                r.efficiency_pct,
                r.timings.init_ms,
                r.timings.mu_ms,
                r.timings.phi0_ms,
                r.timings.c2_ms,
                r.timings.dtiny_ms,
                r.timings.c1_ms,
                r.timings.dhard_ms,
                r.timings.p2_ms,
                r.timings.local_ms,
                r.timings.y_used,
                r.timings.z_used
            )
            .map_err(|e| format!("Write error: {}", e))?;
        }
        bw.flush().map_err(|e| format!("Flush error: {}", e))?;
        println!("Benchmark report saved to: {}", csv_export_path);
    }
    Ok(())
}

fn run_self_tests(include_10_12: bool) -> Result<(), String> {
    print_sys_info();
    println!("Running 128-bit, runtime SIMD presieve, Rayon determinism, .bin codec & Gourdon/DR tests...");

    if isqrt(u128::MAX) != u64::MAX
        || isqrt((1u128 << 100) - 1) != (1u64 << 50) - 1
        || icbrt((1u128 << 99) - 1) != (1u64 << 33) - 1
        || iroot4(1u128 << 100) != (1u64 << 25)
    {
        return Err("FAIL: 128-bit root unit test".to_string());
    }

    {
        let tmp_bin = env::temp_dir().join("prime_gen_selftest_tmp.bin");
        let tmp_str = tmp_bin.to_string_lossy().to_string();
        {
            let mut w = BinaryPrimeWriter::create(&tmp_str, 1, 1000)?;
            let primes = wheel210_sieve_up_to(7919, false);
            if primes.len() != 1000 || *primes.last().unwrap() != 7919 {
                return Err("FAIL: base prime count for binary round-trip".to_string());
            }
            for p in primes {
                w.write_prime(p as u128)?;
            }
            w.finish()?;
        }
        let ok = inspect_or_decode_binary_archive(&tmp_str, "", true)?;
        let _ = std::fs::remove_file(&tmp_str);
        if !ok {
            return Err("FAIL: Binary archive round-trip checksum verification".to_string());
        }
        println!("Binary archive (.bin Delta-ULEB128 + FNV-1a) round-trip check: PASSED");
    }

    {
        let test_x = 5_000_000u64;
        let exact_pi = 348_513u128;
        let ctx = GourdonDRContext::new(test_x as u128, None, None);
        let yz_grid = [
            (171, 171),
            (171, 400),
            (171, 1200),
            (171, 2236),
            (350, 350),
            (350, 900),
            (350, 2236),
            (800, 800),
            (800, 1800),
            (2236, 2236),
        ];
        for (yy, zz) in yz_grid {
            let r64 = ctx.pi_gourdon_impl::<u64>(test_x, yy, zz, None, None);
            let r128 = ctx.pi_gourdon_impl::<u128>(test_x as u128, yy, zz, None, None);
            if r64 != exact_pi || r128 != exact_pi {
                return Err(format!("FAIL: Gourdon/DR (y={}, z={})", yy, zz));
            }
        }
    }

    {
        let saved = get_num_threads();
        if saved > 1 {
            set_num_threads(1);
            let pi_1t = pi_gourdon_dr(100_000_000_000, None, true);
            let hf_1t = h_fast(10_000_000_000, None, true)?;
            set_num_threads(saved);
            let pi_mt = pi_gourdon_dr(100_000_000_000, None, true);
            let hf_mt = h_fast(10_000_000_000, None, true)?;
            if pi_1t != pi_mt
                || pi_mt != 4_118_054_813
                || hf_1t != hf_mt
                || hf_mt != 252_097_800_623
            {
                return Err(format!(
                    "FAIL: 1-thread vs {}-thread equivalence mismatch!",
                    saved
                ));
            }
            println!(
                "Rayon determinism check (1 thread vs {} threads): PASSED",
                saved
            );
        }
    }

    let pi_cases: [(u128, u128); 4] = [
        (1_000_000, 78_498),
        (100_000_000, 5_761_455),
        (10_000_000_000, 455_052_511),
        (1_000_000_000_000, 37_607_912_018),
    ];
    for (x_val, exp_pi) in pi_cases {
        let t0 = Instant::now();
        let got = pi_gourdon_dr(x_val, None, true);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if got != exp_pi {
            return Err(format!("FAIL: pi({}) = {} != {}", x_val, got, exp_pi));
        }
        println!("pi({:>14}) = {:>14}   [{:>8.3} ms]  OK", x_val, got, dt_ms);
    }
    println!("All unit, binary, SIMD, Rayon & Gourdon/DR tests passed.\n");

    let mut test_cases: Vec<(u128, u128)> = vec![
        (1, 2),
        (5, 11),
        (10, 29),
        (25, 97),
        (100, 541),
        (1_000, 7_919),
        (10_000, 104_729),
        (10_001, 104_743),
        (100_000, 1_299_709),
        (1_000_000, 15_485_863),
        (10_000_000, 179_424_673),
        (100_000_000, 2_038_074_743),
        (1_000_000_000, 22_801_763_489),
        (10_000_000_000, 252_097_800_623),
        (100_000_000_000, 2_760_727_302_517),
    ];
    if include_10_12 {
        test_cases.push((1_000_000_000_000, 29_996_224_275_833));
    }

    let total_t0 = Instant::now();
    for &(n_val, expected) in &test_cases {
        let t0 = Instant::now();
        let result = h_fast(n_val, None, true)?;
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if result != expected {
            return Err(format!(
                "FAIL at n={}: got {}, expected {}",
                n_val, result, expected
            ));
        }
        println!(
            "H_Fast({:>13}) = {:>15}   [{:>8.3} ms]  OK",
            n_val, result, dt_ms
        );
    }
    let total_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
    println!("------------------------------------------------------------");
    println!(
        "All {} H_Fast tests passed ({} thread(s)) | Total: {} | Peak RSS: {}",
        test_cases.len(),
        get_num_threads(),
        format_duration(total_ms),
        format_memory(get_peak_rss_kb())
    );
    Ok(())
}

fn read_prompt(prompt: &str) -> Option<String> {
    print!("{}", prompt);
    let _ = io::stdout().flush();
    let mut line = String::new();
    match io::stdin().read_line(&mut line) {
        Ok(0) => None,
        Ok(_) => Some(line.trim().to_string()),
        Err(_) => None,
    }
}

fn run_interactive_menu() -> i32 {
    println!("====================================================================");
    println!(
        "  {} v{} (H_Fast Native Rust Engine | Build {})",
        APP_NAME, APP_VERSION, APP_BUILD_DATE
    );
    println!(
        "  Developer: {} | Threads: {} | SIMD: {:?}",
        APP_DEVELOPER,
        get_num_threads(),
        get_simd_backend()
    );
    println!("  Numeric formats: 1000000 | 1_000_000 | 10^12 | 1e10 | 2.5e9");
    println!(
        "  Large range outputs (> {} primes) are automatically saved to .csv/.txt/.bin.",
        INTERACTIVE_DISPLAY_LIMIT
    );
    println!("====================================================================");

    loop {
        println!("\nSelect an operation:");
        println!("  [1] Compute the n-th prime p_n = H_Fast(n)");
        println!("  [2] Compute a range of primes [p_start .. p_end] (.csv / .txt / .bin)");
        println!("  [3] Compute exact prime count pi(x) via Parallel Gourdon / DR");
        println!("  [4] Inspect or decode a compressed .bin prime archive");
        println!("  [5] Run comparative multi-thread & stage-breakdown benchmark");
        println!("  [6] Run comprehensive verification suite (up to n = 10^12)");
        println!("  [7] Settings (Rayon threads, progress bar, stage timing breakdown)");
        println!("  [8] Display system hardware info (Rayon, SIMD, presieve, L1/L2 cache)");
        println!("  [9] Exit");

        let Some(choice) = read_prompt("Enter choice (1-9): ") else {
            println!("\nEnd of input detected. Exiting.");
            break;
        };
        if choice.is_empty() {
            continue;
        }
        if matches!(choice.as_str(), "9" | "exit" | "quit" | "q") {
            println!("Exiting {}.", APP_NAME);
            break;
        }

        let res: Result<(), String> = match choice.as_str() {
            "1" => (|| {
                let s = read_prompt("Enter prime index n (e.g., 10^12): ")
                    .ok_or_else(|| "Input cancelled.".to_string())?;
                let n_val = parse_u128_expr(&s)?;
                let mut st = StageTimings::default();
                let p_n = h_fast(n_val, Some(&mut st), false)?;
                println!("------------------------------------------------------------");
                println!("Result   : p({}) = {}", n_val, p_n);
                println!("Threads  : {}", get_num_threads());
                println!("Time     : {}", format_duration(st.total_ms));
                println!("Peak RSS : {}", format_memory(get_peak_rss_kb()));
                if get_show_breakdown() {
                    print_stage_breakdown(&st);
                }
                println!("------------------------------------------------------------");
                Ok(())
            })(),
            "2" => (|| {
                let s1 = read_prompt("Enter start index (n_start >= 1): ")
                    .ok_or_else(|| "Input cancelled.".to_string())?;
                let n_start = parse_u128_expr(&s1)?;
                let s2 = read_prompt("Enter end index (n_end >= n_start): ")
                    .ok_or_else(|| "Input cancelled.".to_string())?;
                let n_end = parse_u128_expr(&s2)?;
                if n_start < 1 || n_end < n_start {
                    return Err("Range must satisfy 1 <= n_start <= n_end.".to_string());
                }
                let count = n_end - n_start + 1;
                let (out_file, fmt) = if count > INTERACTIVE_DISPLAY_LIMIT {
                    let f_in = read_prompt(&format!(
                        "Large range ({} primes). Choose export format (csv / txt / bin) [default: csv]: ",
                        count
                    ))
                    .unwrap_or_default();
                    let fmt = if f_in.is_empty() {
                        ExportFormat::Csv
                    } else {
                        parse_export_format(&f_in)?
                    };
                    let def_name = format!(
                        "primes_{}_to_{}{}",
                        n_start,
                        n_end,
                        default_ext_for_format(fmt)
                    );
                    let p_in = read_prompt(&format!(
                        "Enter output file path [default: {}]: ",
                        def_name
                    ))
                    .unwrap_or_default();
                    let out = if p_in.is_empty() { def_name } else { p_in };
                    (out, fmt)
                } else {
                    let p_in = read_prompt(
                        "Optional output file (.csv, .txt, or .bin; press Enter for screen only): ",
                    )
                    .unwrap_or_default();
                    (p_in, ExportFormat::Auto)
                };
                run_prime_range(n_start, n_end, false, out_file, fmt)
            })(),
            "3" => (|| {
                let s = read_prompt("Enter upper bound x (e.g., 10^12): ")
                    .ok_or_else(|| "Input cancelled.".to_string())?;
                let x_val = parse_u128_expr(&s)?;
                let mut st = StageTimings::default();
                let ans = pi_gourdon_dr(x_val, Some(&mut st), false);
                println!("------------------------------------------------------------");
                println!("Result   : pi({}) = {}", x_val, ans);
                println!("Threads  : {}", get_num_threads());
                println!("Time     : {}", format_duration(st.total_ms));
                println!("Peak RSS : {}", format_memory(get_peak_rss_kb()));
                if get_show_breakdown() {
                    print_stage_breakdown(&st);
                }
                println!("------------------------------------------------------------");
                Ok(())
            })(),
            "4" => (|| {
                let bp = read_prompt("Enter path to compressed .bin prime archive: ")
                    .ok_or_else(|| "Input cancelled.".to_string())?;
                if bp.is_empty() {
                    return Err("Archive path cannot be empty.".to_string());
                }
                let dp = read_prompt(
                    "Optional decode target (.csv or .txt, press Enter to inspect only): ",
                )
                .unwrap_or_default();
                let _ = inspect_or_decode_binary_archive(&bp, &dp, false)?;
                Ok(())
            })(),
            "5" => (|| {
                let es = read_prompt("Enter max benchmark exponent k for 10^k (8..13) [default: 11]: ")
                    .unwrap_or_default();
                let max_exp = if es.is_empty() {
                    11
                } else {
                    parse_u128_expr(&es)? as u32
                };
                let ts = read_prompt("Enter thread counts (e.g., 1,2,4) [default: auto]: ")
                    .unwrap_or_default();
                let th_list = if ts.is_empty() {
                    Vec::new()
                } else {
                    parse_thread_list(&ts)?
                };
                let cs = read_prompt(
                    "Optional CSV report file [default: h_fast_benchmark.csv, 'none' to skip]: ",
                )
                .unwrap_or_default();
                let csv_p = if cs.is_empty() {
                    "h_fast_benchmark.csv".to_string()
                } else if cs.eq_ignore_ascii_case("none") || cs.eq_ignore_ascii_case("no") {
                    String::new()
                } else {
                    cs
                };
                run_comparative_benchmark(max_exp, th_list, &csv_p)
            })(),
            "6" => run_self_tests(true),
            "7" => (|| {
                println!(
                    "Current settings -> Threads: {} | Progress: {} | Breakdown: {}",
                    get_num_threads(),
                    get_progress_mode().as_str(),
                    if get_show_breakdown() { "ON" } else { "OFF" }
                );
                println!("  [a] Change Rayon thread count");
                println!("  [b] Change progress bar mode (auto / always / never)");
                println!("  [c] Toggle per-stage timing breakdown");
                let sub = read_prompt("Select setting (a/b/c): ").unwrap_or_default();
                match sub.to_ascii_lowercase().as_str() {
                    "a" => {
                        let ts = read_prompt("Enter thread count (>= 1): ").unwrap_or_default();
                        let tv = parse_u128_expr(&ts)?;
                        if !(1..=1024).contains(&tv) {
                            return Err("Thread count must be between 1 and 1024.".to_string());
                        }
                        set_num_threads(tv as usize);
                        println!("Threads updated to: {}", get_num_threads());
                    }
                    "b" => {
                        let m = read_prompt("Enter mode (auto / always / never): ")
                            .unwrap_or_default();
                        match m.to_ascii_lowercase().as_str() {
                            "auto" => set_progress_mode(ProgressMode::Auto),
                            "always" => set_progress_mode(ProgressMode::Always),
                            "never" => set_progress_mode(ProgressMode::Never),
                            _ => return Err("Expected: auto, always, or never.".to_string()),
                        }
                        println!("Progress mode updated to: {}", get_progress_mode().as_str());
                    }
                    "c" => {
                        let next = !get_show_breakdown();
                        set_show_breakdown(next);
                        println!(
                            "Stage timing breakdown is now: {}",
                            if next { "ON" } else { "OFF" }
                        );
                    }
                    _ => println!("Unchanged."),
                }
                Ok(())
            })(),
            "8" => {
                print_sys_info();
                Ok(())
            }
            _ => {
                println!("Invalid choice. Please enter a number from 1 to 9.");
                Ok(())
            }
        };

        if let Err(e) = res {
            println!("Error: {}", e);
        }
    }
    0
}

fn print_usage(prog: &str) {
    println!("{} v{} (Developer: {} | Build: {})", APP_NAME, APP_VERSION, APP_DEVELOPER, APP_BUILD_DATE);
    println!("Usage:");
    println!("  {}                                        Launch interactive menu", prog);
    println!("  {} --test                                 Run full verification suite (up to 10^12)", prog);
    println!("  {} --test-fast                            Run fast verification suite (up to 10^11)", prog);
    println!("  {} --bench [--bench-scale <k>]            Run comparative multi-thread benchmark", prog);
    println!("             [--bench-threads 1,2,4] [--bench-csv f.csv]");
    println!("  {} <n1> [n2 ...] [--breakdown]            Compute p_n for 128-bit indices", prog);
    println!("  {} <start>..<end> [-o file] [--format f]  Compute prime range (.csv/.txt/.bin)", prog);
    println!("  {} --range <start> <end> [-o file]        Same as <start>..<end> (also start:end)", prog);
    println!("  {} --pi <x> [--breakdown]                 Compute exact pi(x) via Gourdon/DR", prog);
    println!("  {} --inspect <archive.bin>                Inspect & verify compressed .bin archive", prog);
    println!("  {} --decode <in.bin> <out.csv|out.txt>    Decode .bin archive to CSV or TXT", prog);
    println!("  {} -t, --threads <T>                      Set Rayon thread count", prog);
    println!("  {} -o, --output <file>                    Output file path (.csv, .txt, or .bin)", prog);
    println!("  {} --format <csv|txt|bin>                 Explicit output format for ranges", prog);
    println!("  {} --progress / --no-progress             Force enable/disable live progress bar", prog);
    println!("  {} --breakdown                            Print per-stage timing breakdown", prog);
    println!("  {} --sys-info                             Display SIMD, Rayon & L1/L2 cache info", prog);
    println!("  {} -q, --quiet                            Suppress per-prime & progress output", prog);
    println!("  {} -h, --help                             Display this help message\n", prog);
    println!("Supported 128-bit number formats: 1000000, 1_000_000, 1e10, 2.5e9, 10^12");
}

fn run_cli(argv: &[String]) -> Result<i32, String> {
    let prog = argv.first().map(|s| s.as_str()).unwrap_or("Prime_Generator");
    if argv.len() == 1 {
        return Ok(run_interactive_menu());
    }

    let mut quiet = false;
    let mut did_work = false;
    let mut run_bench = false;
    let mut bench_scale = 11u32;
    let mut output_file = String::new();
    let mut bench_csv = String::new();
    let mut bench_threads: Vec<usize> = Vec::new();
    let mut explicit_fmt = ExportFormat::Auto;
    let mut pos_args: Vec<&str> = Vec::new();

    let mut i = 1usize;
    while i < argv.len() {
        let arg = argv[i].as_str();
        match arg {
            "-h" | "--help" => {
                print_usage(prog);
                return Ok(0);
            }
            "-q" | "--quiet" => quiet = true,
            "--progress" => set_progress_mode(ProgressMode::Always),
            "--no-progress" => set_progress_mode(ProgressMode::Never),
            "--breakdown" => set_show_breakdown(true),
            "-t" | "--threads" => {
                i += 1;
                if i >= argv.len() {
                    return Err("Option -t/--threads requires an integer.".to_string());
                }
                let tv = parse_u128_expr(&argv[i])?;
                if !(1..=1024).contains(&tv) {
                    return Err("Thread count must be 1..1024.".to_string());
                }
                set_num_threads(tv as usize);
            }
            "-o" | "--output" => {
                i += 1;
                if i >= argv.len() {
                    return Err("Option -o/--output requires a file path.".to_string());
                }
                output_file = argv[i].clone();
            }
            "--format" => {
                i += 1;
                if i >= argv.len() {
                    return Err("Option --format requires csv, txt, or bin.".to_string());
                }
                explicit_fmt = parse_export_format(&argv[i])?;
            }
            "--bench" => run_bench = true,
            "--bench-scale" => {
                i += 1;
                if i >= argv.len() {
                    return Err("Option --bench-scale requires exponent k (8..13).".to_string());
                }
                bench_scale = parse_u128_expr(&argv[i])? as u32;
                run_bench = true;
            }
            "--bench-threads" => {
                i += 1;
                if i >= argv.len() {
                    return Err("Option --bench-threads requires a comma list.".to_string());
                }
                bench_threads = parse_thread_list(&argv[i])?;
                run_bench = true;
            }
            "--bench-csv" => {
                i += 1;
                if i >= argv.len() {
                    return Err("Option --bench-csv requires a file path.".to_string());
                }
                bench_csv = argv[i].clone();
                run_bench = true;
            }
            _ => pos_args.push(arg),
        }
        i += 1;
    }

    if run_bench {
        did_work = true;
        run_comparative_benchmark(bench_scale, bench_threads, &bench_csv)?;
    }

    let mut j = 0usize;
    while j < pos_args.len() {
        let arg = pos_args[j];
        match arg {
            "--sys-info" | "--cache-info" => {
                did_work = true;
                print_sys_info();
            }
            "--test" => {
                did_work = true;
                run_self_tests(true)?;
            }
            "--test-fast" => {
                did_work = true;
                run_self_tests(false)?;
            }
            "--inspect" => {
                j += 1;
                if j >= pos_args.len() {
                    return Err("Option --inspect requires a .bin path.".to_string());
                }
                did_work = true;
                if !inspect_or_decode_binary_archive(pos_args[j], "", quiet)? {
                    return Ok(1);
                }
            }
            "--decode" => {
                if j + 2 >= pos_args.len() {
                    return Err("Option --decode requires <in.bin> <out.csv|txt>.".to_string());
                }
                did_work = true;
                let ok = inspect_or_decode_binary_archive(pos_args[j + 1], pos_args[j + 2], quiet)?;
                j += 2;
                if !ok {
                    return Ok(1);
                }
            }
            "--pi" => {
                j += 1;
                if j >= pos_args.len() {
                    return Err("Option --pi requires an integer argument.".to_string());
                }
                did_work = true;
                let x = parse_u128_expr(pos_args[j])?;
                let mut st = StageTimings::default();
                let res = pi_gourdon_dr(x, Some(&mut st), quiet);
                println!(
                    "pi({}) = {}   [Threads: {} | Time: {} | Peak RSS: {}]",
                    x,
                    res,
                    get_num_threads(),
                    format_duration(st.total_ms),
                    format_memory(get_peak_rss_kb())
                );
                if get_show_breakdown() {
                    print_stage_breakdown(&st);
                }
            }
            "--range" => {
                if j + 2 >= pos_args.len() {
                    return Err("Option --range requires <start> and <end>.".to_string());
                }
                did_work = true;
                let n_start = parse_u128_expr(pos_args[j + 1])?;
                let n_end = parse_u128_expr(pos_args[j + 2])?;
                j += 2;
                run_prime_range(n_start, n_end, quiet, output_file.clone(), explicit_fmt)?;
            }
            _ => {
                if let Some((a, b)) = arg.split_once("..") {
                    did_work = true;
                    run_prime_range(
                        parse_u128_expr(a)?,
                        parse_u128_expr(b)?,
                        quiet,
                        output_file.clone(),
                        explicit_fmt,
                    )?;
                } else if let Some((a, b)) = arg.split_once(':') {
                    did_work = true;
                    run_prime_range(
                        parse_u128_expr(a)?,
                        parse_u128_expr(b)?,
                        quiet,
                        output_file.clone(),
                        explicit_fmt,
                    )?;
                } else {
                    did_work = true;
                    let n_val = parse_u128_expr(arg)?;
                    let mut st = StageTimings::default();
                    let p_n = h_fast(n_val, Some(&mut st), quiet)?;
                    println!(
                        "H_Fast({}) = {}   [Threads: {} | Time: {} | Peak RSS: {}]",
                        n_val,
                        p_n,
                        get_num_threads(),
                        format_duration(st.total_ms),
                        format_memory(get_peak_rss_kb())
                    );
                    if get_show_breakdown() {
                        print_stage_breakdown(&st);
                    }
                }
            }
        }
        j += 1;
    }

    if !did_work {
        return Ok(run_interactive_menu());
    }
    Ok(0)
}

fn main() {
    let _ = get_simd_backend();
    let _ = get_flat_phi();
    let _ = get_cache_config();
    let _ = get_wheel210_presieve();
    let _ = get_odd_presieve();

    let argv: Vec<String> = env::args().collect();
    match run_cli(&argv) {
        Ok(code) => {
            if code != 0 {
                process::exit(code);
            }
        }
        Err(msg) => {
            eprintln!("Error: {}\nUse --help for usage.", msg);
            process::exit(1);
        }
    }
}
