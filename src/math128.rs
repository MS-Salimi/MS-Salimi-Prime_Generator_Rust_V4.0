/*
 * =============================================================================
 * Prime Generator (H_Fast v4.0) - Pure-Integer 128-Bit Mathematics Module
 * =============================================================================
 *
 * Purpose of Design and Execution:
 *   Implements zero-floating-point 128-bit unsigned/signed integer arithmetic,
 *   exact integer roots (isqrt, icbrt, iroot4, iroot_k), branchless 64-bit
 *   reciprocal division (fast_div_u64), 12-decimal fixed-point natural
 *   logarithm, optimal-truncation Li(x), pure-integer Riemann R(x) and inverse
 *   R^{-1}(n) prime estimators, unconditional Rosser-Schoenfeld bracketing,
 *   and exact 128-bit numeric expression parsing (10^12, 2.5e9, 1_000_000).
 *
 * Required Inputs:
 *   - Integer indices n >= 1, bounds x >= 0, or numeric strings for parsing.
 *
 * Produced Outputs:
 *   - Exact integer roots, unconditional brackets [L, U], sharp R^{-1}(n)
 *     estimates clamped inside [L, U], and validated u128 parsed values.
 * =============================================================================
 */

#[inline(always)]
pub const fn bit_length_u64(x: u64) -> u32 {
    64 - x.leading_zeros()
}

#[inline(always)]
pub const fn bit_length(x: u128) -> u32 {
    128 - x.leading_zeros()
}

#[inline(always)]
pub const fn make_recip64(d: u64) -> u64 {
    ((1u128 << 64) / (d as u128)) as u64
}

#[inline(always)]
pub const fn fast_div_u64(x: u64, d: u64, recip: u64) -> u64 {
    let q = (((x as u128) * (recip as u128)) >> 64) as u64;
    q + ((x.wrapping_sub(q.wrapping_mul(d)) >= d) as u64)
}

#[inline(always)]
pub const fn mul_div_u128(x: u128, num: u64, den: u64) -> u128 {
    let d = den as u128;
    let n = num as u128;
    let q = x / d;
    let r = x % d;
    q * n + (r * n) / d
}

#[inline]
pub fn isqrt_u64(x: u64) -> u64 {
    if x < 2 {
        return x;
    }
    let mut r = 1u64 << ((bit_length_u64(x) + 1) >> 1);
    loop {
        let nr = (r + x / r) >> 1;
        if nr >= r {
            return r;
        }
        r = nr;
    }
}

#[inline]
pub fn isqrt(x: u128) -> u64 {
    if x <= u64::MAX as u128 {
        return isqrt_u64(x as u64);
    }
    let mut r = 1u128 << ((bit_length(x) + 1) >> 1);
    loop {
        let nr = (r + x / r) >> 1;
        if nr >= r {
            return r as u64;
        }
        r = nr;
    }
}

#[inline]
pub fn icbrt(x: u128) -> u64 {
    if x < 2 {
        return x as u64;
    }
    let mut r = 1u128 << ((bit_length(x) + 2) / 3);
    loop {
        let nr = (2 * r + x / (r * r)) / 3;
        if nr >= r {
            return r as u64;
        }
        r = nr;
    }
}

#[inline]
pub fn iroot4(x: u128) -> u64 {
    isqrt_u64(isqrt(x))
}

#[inline]
pub fn iroot_k(x: u128, k: u32) -> u128 {
    if k <= 1 || x < 2 {
        return x;
    }
    if k == 2 {
        return isqrt(x) as u128;
    }
    if k == 3 {
        return icbrt(x) as u128;
    }
    if k == 4 {
        return iroot4(x) as u128;
    }
    let bits = bit_length(x);
    if bits <= k {
        return 1;
    }
    let mut r = 1u128 << ((bits + k - 1) / k);
    loop {
        let mut rk1 = 1u128;
        let mut overflow = false;
        for _ in 0..(k - 1) {
            match rk1.checked_mul(r) {
                Some(v) => rk1 = v,
                None => {
                    overflow = true;
                    break;
                }
            }
        }
        let q = if overflow { 0u128 } else { x / rk1 };
        let nr = (((k as u128) - 1) * r + q) / (k as u128);
        if nr >= r {
            return r;
        }
        r = nr;
    }
}

pub const FP_SCALE_U64: u64 = 1_000_000_000_000;
pub const FP_SCALE: i128 = 1_000_000_000_000;
pub const LN2_FIXED: i128 = 693_147_180_560;
pub const LN_FP_SCALE: i128 = 27_631_021_115_929;

#[inline]
pub fn ln_fixed(x: u128) -> i128 {
    if x <= 1 {
        return 0;
    }
    let mut k = bit_length(x) - 1;
    let top64 = if k >= 63 {
        (x >> (k - 63)) as u64
    } else {
        (x as u64) << (63 - k)
    };
    let mut r_s = ((top64 as u128) * (FP_SCALE_U64 as u128)) >> 63;
    if r_s > 1_414_213_562_373 {
        r_s >>= 1;
        k += 1;
    }
    let rs = r_s as i128;
    let t = ((rs - FP_SCALE) * FP_SCALE) / (rs + FP_SCALE);
    let t2 = (t * t) / FP_SCALE;
    let mut term = t;
    let mut sum = term;
    for denom in [3i128, 5, 7, 9, 11, 13, 15] {
        term = (term * t2) / FP_SCALE;
        sum += term / denom;
    }
    LN2_FIXED * (k as i128) + 2 * sum
}

#[inline]
pub fn li_approx_int(x: u128) -> u128 {
    if x < 3 {
        return 0;
    }
    let lx = ln_fixed(x);
    if lx <= FP_SCALE {
        return x;
    }
    let max_k = ((lx / FP_SCALE) as i32 - 1).clamp(1, 32);
    let mut term = FP_SCALE;
    let mut series = FP_SCALE;
    for k in 1..=max_k {
        let t_next = mul_div_u128((term as u128) * (k as u128), FP_SCALE_U64, lx as u64);
        if t_next == 0 || (t_next as i128) > term {
            break;
        }
        term = t_next as i128;
        series += term;
    }
    mul_div_u128(x, series as u64, lx as u64)
}

#[inline]
pub fn riemann_r_int(x: u128) -> u128 {
    if x < 2 {
        return 0;
    }
    const MU30: [i8; 31] = [
        0, 1, -1, -1, 0, -1, 1, -1, 0, 0, 1, -1, 0, -1, 1, 1, 0, -1, 0, -1, 0, 1, 1, -1, 0, 0, 1,
        0, 0, -1, -1,
    ];
    let mut sum = li_approx_int(x) as i128;
    for k in 2u32..=30u32 {
        let mk = MU30[k as usize];
        if mk == 0 {
            continue;
        }
        let rk = iroot_k(x, k);
        if rk < 10 {
            break;
        }
        let lik = li_approx_int(rk);
        let contrib = ((lik + ((k >> 1) as u128)) / (k as u128)) as i128;
        sum += (mk as i128) * contrib;
    }
    if sum > 0 {
        sum as u128
    } else {
        0
    }
}

pub fn rosser_schoenfeld_bracket(n: u128) -> Result<(u128, u128), String> {
    let bn = bit_length(n) - 1;
    let bbn = bit_length_u64(bn as u64) - 1;
    let bbn1 = bit_length_u64((bn as u64) + 1) - 1;

    let lo_mult = 693u64 * ((bn + bbn - 2) as u64);
    let hi_mult = 694u64 * ((bn + bbn1 + 2) as u64);

    if n > (u128::MAX / (hi_mult as u128)) * 1000u128 {
        return Err("Upper bound for p_n exceeds 128-bit unsigned integer range.".to_string());
    }

    let l = mul_div_u128(n, lo_mult, 1000) + 1;
    let u = mul_div_u128(n, hi_mult, 1000);
    Ok((l, u))
}

pub fn li_inv_estimate(n: u128, l: u128, u: u128) -> u128 {
    let lnn = ln_fixed(n);
    let lnlnn = ln_fixed(lnn as u128) - LN_FP_SCALE;
    let coeff = lnn + lnlnn - FP_SCALE;

    let mut x0 = if coeff > 0 {
        mul_div_u128(n, coeff as u64, FP_SCALE_U64).clamp(l, u)
    } else {
        l
    };

    for _ in 0..4 {
        let li_x = li_approx_int(x0);
        let lx = ln_fixed(x0) as u64;
        let next_x = if n >= li_x {
            let step = mul_div_u128(n - li_x, lx, FP_SCALE_U64);
            if step >= u - x0 { u } else { x0 + step }
        } else {
            let step = mul_div_u128(li_x - n, lx, FP_SCALE_U64);
            if step >= x0 - l { l } else { x0 - step }
        };
        if next_x == x0 {
            break;
        }
        x0 = next_x;
    }
    x0
}

pub fn riemann_r_inv_estimate(n: u128, l: u128, u: u128) -> u128 {
    let lnn = ln_fixed(n);
    let lnlnn = ln_fixed(lnn as u128) - LN_FP_SCALE;
    let coeff = lnn + lnlnn - FP_SCALE;

    let mut x0 = if coeff > 0 {
        mul_div_u128(n, coeff as u64, FP_SCALE_U64).clamp(l, u)
    } else {
        l
    };

    for _ in 0..6 {
        let rx = riemann_r_int(x0);
        let lx = ln_fixed(x0) as u64;
        let next_x = if n >= rx {
            let step = mul_div_u128(n - rx, lx, FP_SCALE_U64);
            if step >= u - x0 { u } else { x0 + step }
        } else {
            let step = mul_div_u128(rx - n, lx, FP_SCALE_U64);
            if step >= x0 - l { l } else { x0 - step }
        };
        if next_x == x0 {
            break;
        }
        x0 = next_x;
    }
    x0
}

pub fn pow10_u128_checked(exp: u32) -> Result<u128, String> {
    if exp > 38 {
        return Err("Power of 10 exceeds 128-bit unsigned integer range.".to_string());
    }
    let mut res = 1u128;
    for _ in 0..exp {
        res *= 10;
    }
    Ok(res)
}

pub fn parse_u128_expr(raw: &str) -> Result<u128, String> {
    let s: String = raw
        .chars()
        .filter(|c| *c != '_' && *c != ',' && !c.is_whitespace())
        .collect();
    if s.is_empty() {
        return Err("Empty numeric input.".to_string());
    }

    let parse_plain = |part: &str| -> Result<u128, String> {
        if part.is_empty() {
            return Err("Invalid number format.".to_string());
        }
        let mut val = 0u128;
        for ch in part.chars() {
            if !ch.is_ascii_digit() {
                return Err(format!("Invalid character in integer: {}", part));
            }
            let d = (ch as u8 - b'0') as u128;
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add(d))
                .ok_or_else(|| "Integer exceeds 128-bit unsigned range.".to_string())?;
        }
        Ok(val)
    };

    if let Some(caret) = s.find('^') {
        let mut b = parse_plain(&s[..caret])?;
        let mut e = parse_plain(&s[caret + 1..])?;
        let mut res = 1u128;
        while e > 0 {
            if (e & 1) != 0 {
                res = res
                    .checked_mul(b)
                    .ok_or_else(|| "Power expression exceeds 128-bit unsigned range.".to_string())?;
            }
            e >>= 1;
            if e > 0 {
                b = b
                    .checked_mul(b)
                    .ok_or_else(|| "Power expression exceeds 128-bit unsigned range.".to_string())?;
            }
        }
        return Ok(res);
    }

    if let Some(epos) = s.find(['e', 'E']) {
        let mut mant = s[..epos].to_string();
        let exp128 = parse_plain(&s[epos + 1..])?;
        if exp128 > 38 {
            return Err("Scientific exponent exceeds 128-bit unsigned range.".to_string());
        }
        let exp = exp128 as u32;
        let mut frac_digits = 0u32;
        if let Some(dot) = mant.find('.') {
            frac_digits = (mant.len() - dot - 1) as u32;
            mant.remove(dot);
        }
        if exp < frac_digits {
            return Err(format!("Non-integer value in scientific notation: {}", s));
        }
        let coeff = parse_plain(&mant)?;
        let scale = pow10_u128_checked(exp - frac_digits)?;
        return coeff
            .checked_mul(scale)
            .ok_or_else(|| "Scientific value exceeds 128-bit unsigned range.".to_string());
    }

    parse_plain(&s)
}

pub fn parse_thread_list(raw: &str) -> Result<Vec<usize>, String> {
    let mut list = Vec::new();
    for tok in raw.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let t = parse_u128_expr(trimmed)?;
        if !(1..=1024).contains(&t) {
            return Err("Thread count in list must be between 1 and 1024.".to_string());
        }
        let ti = t as usize;
        if !list.contains(&ti) {
            list.push(ti);
        }
    }
    if list.is_empty() {
        list.push(1);
    }
    list.sort_unstable();
    Ok(list)
}
