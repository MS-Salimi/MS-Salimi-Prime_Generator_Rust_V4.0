/*
 * =============================================================================
 * Prime Generator (H_Fast v4.0) - Rust Library Root (src/lib.rs)
 * =============================================================================
 *
 * Purpose of Design and Execution:
 *   Exposes the modular 128-bit pure-integer Prime Generator (H_Fast v4.0)
 *   computational core, SIMD presieving layer, Gourdon/Deleglise-Rivat prime
 *   counter, compressed HFPR v1 binary archive codec, and cross-platform peak
 *   RSS telemetry for both the standalone CLI/interactive executable and the
 *   Path 8 integration stress suite.
 *
 * Required Inputs:
 *   - Library function calls from src/main.rs or tests/path8_stress.rs.
 *
 * Produced Outputs:
 *   - Public Rust API for exact p_n, pi(x), segmented prime generation,
 *     binary archive encoding/decoding, and hardware telemetry.
 * =============================================================================
 */

pub mod archive;
pub mod gourdon;
pub mod math128;
pub mod sieve;
pub mod simd;
pub mod wheel;

pub const APP_NAME: &str = "Prime Generator";
pub const APP_VERSION: &str = "4.0.0";
pub const APP_DEVELOPER: &str = "MS_Salimi";
pub const APP_BUILD_DATE: &str = "2026-12-22";

/// Threshold above which prime range outputs are automatically saved to disk.
pub const INTERACTIVE_DISPLAY_LIMIT: u128 = 100;

/// Returns peak resident memory usage in KB (native Win32 on Windows, /proc on Linux).
#[cfg(target_os = "windows")]
pub fn get_peak_rss_kb() -> u64 {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            ppsmemcounters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    unsafe {
        let mut pmc = core::mem::zeroed::<ProcessMemoryCounters>();
        pmc.cb = core::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            (pmc.peak_working_set_size as u64) / 1024
        } else {
            0
        }
    }
}

#[cfg(target_os = "linux")]
pub fn get_peak_rss_kb() -> u64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    if let Ok(kb) = tok.parse::<u64>() {
                        return kb;
                    }
                }
            }
        }
    }
    0
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
pub fn get_peak_rss_kb() -> u64 {
    0
}

pub fn format_memory(kb: u64) -> String {
    if kb == 0 {
        return "N/A".to_string();
    }
    if kb >= 1024 {
        format!("{:.2} MB", (kb as f64) / 1024.0)
    } else {
        format!("{} KB", kb)
    }
}

pub fn format_duration(ms: f64) -> String {
    if ms >= 1000.0 {
        format!("{:.3} s", ms / 1000.0)
    } else {
        format!("{:.3} ms", ms)
    }
}
