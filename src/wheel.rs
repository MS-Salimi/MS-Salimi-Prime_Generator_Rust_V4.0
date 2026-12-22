/*
 * =============================================================================
 * Prime Generator (H_Fast v4.0) - Wheel-210 / Wheel-30 Tables & CompactPiTable
 * =============================================================================
 *
 * Purpose of Design and Execution:
 *   Provides compile-time (const fn) Wheel-210 and Wheel-30 residue/step lookup
 *   tables, the flat L1/L2-resident FlatPhiTable for tiny partial sieve counts
 *   phi(x, a) (a <= 6), the 60x-compressed Wheel-30 CompactPiTable (16 bytes
 *   per 240 integers), and hardware cache configuration sizing.
 *
 * Required Inputs:
 *   - Sorted 32-bit base primes slice and integer upper bound `limit` to build
 *     CompactPiTable, or integer queries x >= 0.
 *
 * Produced Outputs:
 *   - O(1) exact partial sieve values phi(x, a), O(1) compact prime counts
 *     pi(x), and wheel index mappings for Wheel-210 and Wheel-30 sieves.
 * =============================================================================
 */

use std::sync::OnceLock;

const fn build_wheel210_res() -> [u32; 48] {
    let mut res = [0u32; 48];
    let mut idx = 0usize;
    let mut r = 0u32;
    while r < 210 {
        if (r % 2 != 0) && (r % 3 != 0) && (r % 5 != 0) && (r % 7 != 0) {
            res[idx] = r;
            idx += 1;
        }
        r += 1;
    }
    res
}

const fn build_wheel210_offset() -> [u32; 112] {
    let res = build_wheel210_res();
    let mut off = [0u32; 112];
    let mut r = 0usize;
    while r < 112 {
        off[r] = ((r / 48) as u32) * 210 + res[r % 48];
        r += 1;
    }
    off
}

const fn build_phi4_tab() -> [u32; 210] {
    let mut tab = [0u32; 210];
    let mut cnt = 0u32;
    let mut r = 1usize;
    while r < 210 {
        if (r % 2 != 0) && (r % 3 != 0) && (r % 5 != 0) && (r % 7 != 0) {
            cnt += 1;
        }
        tab[r] = cnt;
        r += 1;
    }
    tab
}

const fn build_wheel210_gap() -> [u8; 48] {
    let res = build_wheel210_res();
    let mut gap = [0u8; 48];
    let mut t = 0usize;
    while t < 47 {
        gap[t] = (res[t + 1] - res[t]) as u8;
        t += 1;
    }
    gap[47] = (210 + res[0] - res[47]) as u8;
    gap
}

const fn build_wheel210_base_idx() -> [[u16; 48]; 48] {
    let res = build_wheel210_res();
    let phi4 = build_phi4_tab();
    let mut base = [[0u16; 48]; 48];
    let mut a = 0usize;
    while a < 48 {
        let ra = res[a];
        let mut t = 0usize;
        while t < 48 {
            let prod = ra * res[t];
            base[a][t] = (48 * (prod / 210) + phi4[(prod % 210) as usize] - 1) as u16;
            t += 1;
        }
        a += 1;
    }
    base
}

const fn build_wheel210_step_add() -> [[u16; 48]; 48] {
    let res = build_wheel210_res();
    let base = build_wheel210_base_idx();
    let mut step = [[0u16; 48]; 48];
    let mut a = 0usize;
    while a < 48 {
        let mut t = 0usize;
        while t < 47 {
            step[a][t] = base[a][t + 1] - base[a][t];
            t += 1;
        }
        step[a][47] = (48 * res[a] + (a as u32) - (base[a][47] as u32)) as u16;
        a += 1;
    }
    step
}

pub const WHEEL_210_RES: [u32; 48] = build_wheel210_res();
pub const WHEEL_210_OFFSET: [u32; 112] = build_wheel210_offset();
pub const PHI4_TAB: [u32; 210] = build_phi4_tab();
pub const WHEEL_210_GAP: [u8; 48] = build_wheel210_gap();
pub const WHEEL_BASE_IDX: [[u16; 48]; 48] = build_wheel210_base_idx();
pub const WHEEL_STEP_ADD: [[u16; 48]; 48] = build_wheel210_step_add();

#[inline(always)]
pub fn phi4_u32(x: u32) -> u32 {
    if x == 0 {
        return 0;
    }
    let q = x / 210;
    48 * q + PHI4_TAB[(x - q * 210) as usize]
}

#[inline(always)]
pub fn phi4_u64(x: u64) -> u64 {
    if x == 0 {
        return 0;
    }
    48 * (x / 210) + (PHI4_TAB[(x % 210) as usize] as u64)
}

#[inline(always)]
pub fn phi4(x: u128) -> u128 {
    if x <= u64::MAX as u128 {
        return phi4_u64(x as u64) as u128;
    }
    48u128 * (x / 210) + (PHI4_TAB[(x % 210) as usize] as u128)
}

pub const W30_RES: [u32; 8] = [1, 7, 11, 13, 17, 19, 23, 29];

const fn build_w30_cnt() -> [u8; 30] {
    let mut c = [0u8; 30];
    let mut acc = 0u8;
    let mut r = 0usize;
    while r < 30 {
        if (r % 2 != 0) && (r % 3 != 0) && (r % 5 != 0) {
            acc += 1;
        }
        c[r] = acc;
        r += 1;
    }
    c
}

const fn build_w30_res_idx() -> [i8; 30] {
    let mut idx = [-1i8; 30];
    let mut cur = 0i8;
    let mut r = 0usize;
    while r < 30 {
        if (r % 2 != 0) && (r % 3 != 0) && (r % 5 != 0) {
            idx[r] = cur;
            cur += 1;
        }
        r += 1;
    }
    idx
}

const fn build_w30_gap() -> [u8; 8] {
    let mut g = [0u8; 8];
    let mut i = 0usize;
    while i < 7 {
        g[i] = (W30_RES[i + 1] - W30_RES[i]) as u8;
        i += 1;
    }
    g[7] = (30 + W30_RES[0] - W30_RES[7]) as u8;
    g
}

const fn build_w30_base_idx() -> [[u16; 8]; 8] {
    let cnt = build_w30_cnt();
    let mut b = [[0u16; 8]; 8];
    let mut a = 0usize;
    while a < 8 {
        let mut t = 0usize;
        while t < 8 {
            let prod = W30_RES[a] * W30_RES[t];
            b[a][t] = (8 * (prod / 30) + (cnt[(prod % 30) as usize] as u32) - 1) as u16;
            t += 1;
        }
        a += 1;
    }
    b
}

const fn build_w30_step_add() -> [[u16; 8]; 8] {
    let base = build_w30_base_idx();
    let mut st = [[0u16; 8]; 8];
    let mut a = 0usize;
    while a < 8 {
        let mut t = 0usize;
        while t < 7 {
            st[a][t] = base[a][t + 1] - base[a][t];
            t += 1;
        }
        st[a][7] = (8 * W30_RES[a] + (a as u32) - (base[a][7] as u32)) as u16;
        a += 1;
    }
    st
}

const fn build_w30_mask_tab() -> [u64; 240] {
    let mut tab = [0u64; 240];
    let mut mask = 0u64;
    let mut bit = 0u32;
    let mut r = 0usize;
    while r < 240 {
        if (r % 2 != 0) && (r % 3 != 0) && (r % 5 != 0) {
            mask |= 1u64 << bit;
            bit += 1;
        }
        tab[r] = mask;
        r += 1;
    }
    tab
}

const fn build_w30_bit_idx() -> [i8; 240] {
    let mut idx = [-1i8; 240];
    let mut bit = 0i8;
    let mut r = 0usize;
    while r < 240 {
        if (r % 2 != 0) && (r % 3 != 0) && (r % 5 != 0) {
            idx[r] = bit;
            bit += 1;
        }
        r += 1;
    }
    idx
}

pub const W30_CNT: [u8; 30] = build_w30_cnt();
pub const W30_RES_IDX: [i8; 30] = build_w30_res_idx();
pub const W30_GAP: [u8; 8] = build_w30_gap();
pub const W30_BASE_IDX: [[u16; 8]; 8] = build_w30_base_idx();
pub const W30_STEP_ADD: [[u16; 8]; 8] = build_w30_step_add();
pub const W30_MASK_TAB: [u64; 240] = build_w30_mask_tab();
pub const W30_BIT_IDX: [i8; 240] = build_w30_bit_idx();

#[inline(always)]
pub fn w30_count(x: u64) -> u64 {
    if x == 0 {
        0
    } else {
        8 * (x / 30) + (W30_CNT[(x % 30) as usize] as u64)
    }
}

#[inline(always)]
pub fn w30_val(k: usize) -> u32 {
    30 * ((k >> 3) as u32) + W30_RES[k & 7]
}

pub struct FlatPhiTable {
    data: Vec<u16>,
}

impl FlatPhiTable {
    const PRIMORIAL: [u32; 7] = [1, 2, 6, 30, 210, 2310, 30030];
    const TOTIENT: [u32; 7] = [1, 1, 2, 8, 48, 480, 5760];
    const OFFSET: [usize; 7] = [0, 0, 0, 6, 36, 246, 2556];
    const TOTAL_SIZE: usize = 2556 + 30030;

    fn new() -> Self {
        let mut data = vec![0u16; Self::TOTAL_SIZE];
        const PRIMES: [u32; 6] = [2, 3, 5, 7, 11, 13];
        for a in 2..=6 {
            let m = Self::PRIMORIAL[a];
            let off = Self::OFFSET[a];
            let mut cnt = 0u16;
            data[off] = 0;
            for r in 1..m {
                let mut coprime = true;
                for &p in &PRIMES[..a] {
                    if r % p == 0 {
                        coprime = false;
                        break;
                    }
                }
                if coprime {
                    cnt += 1;
                }
                data[off + (r as usize)] = cnt;
            }
        }
        Self { data }
    }

    #[inline(always)]
    pub fn phi_u64(&self, x: u64, a: u32) -> u64 {
        if x == 0 {
            return 0;
        }
        if a == 0 {
            return x;
        }
        if a == 1 {
            return (x + 1) >> 1;
        }
        let au = a as usize;
        let m = Self::PRIMORIAL[au] as u64;
        (Self::TOTIENT[au] as u64) * (x / m)
            + (self.data[Self::OFFSET[au] + (x % m) as usize] as u64)
    }

    #[inline(always)]
    pub fn phi(&self, x: u128, a: u32) -> u128 {
        if x <= u64::MAX as u128 {
            return self.phi_u64(x as u64, a) as u128;
        }
        if a == 0 {
            return x;
        }
        if a == 1 {
            return (x + 1) >> 1;
        }
        let au = a as usize;
        let m = Self::PRIMORIAL[au] as u128;
        (Self::TOTIENT[au] as u128) * (x / m)
            + (self.data[Self::OFFSET[au] + (x % m) as usize] as u128)
    }
}

pub fn get_flat_phi() -> &'static FlatPhiTable {
    static TABLE: OnceLock<FlatPhiTable> = OnceLock::new();
    TABLE.get_or_init(FlatPhiTable::new)
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct PiBlock {
    pub bits: u64,
    pub count: u32,
    pub _pad: u32,
}

#[derive(Default)]
pub struct CompactPiTable {
    blocks: Vec<PiBlock>,
    limit: u64,
}

impl CompactPiTable {
    pub fn build(limit: u64, base_primes: &[u32]) -> Self {
        let num_blocks = (limit / 240 + 1) as usize;
        let mut blocks = vec![PiBlock::default(); num_blocks];

        for &p in base_primes {
            if (p as u64) > limit {
                break;
            }
            if p >= 7 {
                let blk = (p / 240) as usize;
                let bit = W30_BIT_IDX[(p % 240) as usize] as u32;
                blocks[blk].bits |= 1u64 << bit;
            }
        }

        let mut acc = 3u32;
        for blk in &mut blocks {
            blk.count = acc;
            acc += blk.bits.count_ones();
        }

        Self { blocks, limit }
    }

    #[inline(always)]
    pub fn pi(&self, x: u64) -> u32 {
        if x < 7 {
            const SMALL_PI: [u8; 7] = [0, 0, 1, 2, 2, 3, 3];
            return SMALL_PI[x as usize] as u32;
        }
        let xu = x as u32;
        let idx = xu / 240;
        let rem = xu - idx * 240;
        let blk = &self.blocks[idx as usize];
        blk.count + (blk.bits & W30_MASK_TAB[rem as usize]).count_ones()
    }

    #[inline(always)]
    pub fn lookup_split(&self, blk_idx: u32, rem: u32) -> u32 {
        let blk = &self.blocks[blk_idx as usize];
        blk.count + (blk.bits & W30_MASK_TAB[rem as usize]).count_ones()
    }

    #[inline(always)]
    pub fn limit(&self) -> u64 {
        self.limit
    }

    #[inline(always)]
    pub fn memory_bytes(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<PiBlock>()
    }
}

#[derive(Clone, Copy)]
pub struct CacheConfig {
    pub l1d_bytes: usize,
    pub l2_bytes: usize,
    pub d_hard_wheels: u64,
    pub p2_wheels: u64,
    pub sieve_span: u64,
    pub detected: bool,
}

impl CacheConfig {
    fn detect() -> Self {
        let mut l1d_bytes: usize = 32_768;
        let mut l2_bytes: usize = 262_144;
        #[cfg(target_os = "linux")]
        let mut detected = false;
        #[cfg(not(target_os = "linux"))]
        let detected = false;

        #[cfg(target_os = "linux")]
        {
            if let Ok(s) = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index0/size")
            {
                if let Some(bytes) = parse_cache_size(&s) {
                    l1d_bytes = bytes;
                    detected = true;
                }
            }
            if let Ok(s) = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index2/size")
            {
                if let Some(bytes) = parse_cache_size(&s) {
                    l2_bytes = bytes;
                    detected = true;
                }
            }
        }

        l1d_bytes = l1d_bytes.clamp(16_384, 262_144);
        l2_bytes = l2_bytes.clamp(131_072, 16_777_216);

        let target_d_bytes = (l1d_bytes as u64 * 9) / 10;
        let dw = (((target_d_bytes * 4) / 39) + 256) & !511u64;
        let d_hard_wheels = dw.clamp(1024, 8192);

        let target_p2_bytes = ((l1d_bytes as u64 * 3) / 4)
            .max(24_576)
            .min((l2_bytes as u64) / 4);
        let pw = ((target_p2_bytes / 6) + 512) & !1023u64;
        let p2_wheels = pw.clamp(2048, 16384);

        Self {
            l1d_bytes,
            l2_bytes,
            d_hard_wheels,
            p2_wheels,
            sieve_span: 210 * p2_wheels,
            detected,
        }
    }
}

#[cfg(target_os = "linux")]
fn parse_cache_size(s: &str) -> Option<usize> {
    let t = s.trim();
    if let Some(num) = t.strip_suffix('K') {
        num.parse::<usize>().ok().map(|v| v * 1024)
    } else if let Some(num) = t.strip_suffix('M') {
        num.parse::<usize>().ok().map(|v| v * 1024 * 1024)
    } else {
        t.parse::<usize>().ok()
    }
}

pub fn get_cache_config() -> &'static CacheConfig {
    static CFG: OnceLock<CacheConfig> = OnceLock::new();
    CFG.get_or_init(CacheConfig::detect)
}
