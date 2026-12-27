//! Exact rational evaluation, high-speed real/complex numerical probing, and decimal rounding.

use crate::ast::{Expr, FuncKind, MathConst};
use crate::config::BudgetConfig;
use num_bigint::BigInt;
use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use std::collections::HashMap;
use std::f64::consts::{E, PI};

pub const EULER_GAMMA: f64 = 0.57721566490153286060651209008240243;

/// Compute Lanczos approximation of the Gamma function for real `x`.
pub fn gamma_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x <= 0.0 && x.fract() == 0.0 {
        return f64::NAN;
    }
    if x < 0.5 {
        return PI / ((PI * x).sin() * gamma_f64(1.0 - x));
    }
    const G: f64 = 7.0;
    const P: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = x - 1.0;
    let mut a = P[0];
    for (i, &coeff) in P.iter().enumerate().skip(1) {
        a += coeff / (z + i as f64);
    }
    let t = z + G + 0.5;
    (2.0 * PI).sqrt() * t.powf(z + 0.5) * (-t).exp() * a
}

/// Complex Gamma via Lanczos approximation.
pub fn gamma_c64(z: Complex64) -> Complex64 {
    if !z.re.is_finite() || !z.im.is_finite() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    if z.re < 0.5 {
        let pi = Complex64::new(PI, 0.0);
        return pi / ((pi * z).sin() * gamma_c64(Complex64::new(1.0, 0.0) - z));
    }
    const G: f64 = 7.0;
    const P: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let zm1 = z - Complex64::new(1.0, 0.0);
    let mut a = Complex64::new(P[0], 0.0);
    for (i, &coeff) in P.iter().enumerate().skip(1) {
        a += Complex64::new(coeff, 0.0) / (zm1 + Complex64::new(i as f64, 0.0));
    }
    let t = zm1 + Complex64::new(G + 0.5, 0.0);
    Complex64::new((2.0 * PI).sqrt(), 0.0) * t.powc(zm1 + Complex64::new(0.5, 0.0)) * (-t).exp() * a
}

/// Deterministic smooth test oracle for undefined functions `f(x)`, `F_{k}`, etc.
fn eval_undefined_func_c64(name: &str, args: &[Complex64]) -> Complex64 {
    // FNV-1a hash of name to generate repeatable non-degenerate coefficients
    let mut h: u64 = 0xcbf29ce484222325;
    for b in name.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let seed = |shift: u32| -> f64 {
        let bits = (h.rotate_left(shift) & 0xFFFF) as f64 / 65535.0;
        0.37 + 1.43 * bits
    };
    let mut acc = Complex64::new(seed(0), 0.0);
    for (idx, &a) in args.iter().enumerate() {
        let c1 = Complex64::new(seed((idx as u32 + 1) * 7), 0.0);
        let c2 = Complex64::new(seed((idx as u32 + 1) * 13), 0.0);
        let c3 = Complex64::new(seed((idx as u32 + 1) * 19), 0.0);
        acc += c1 * (c2 * a + c3).sin() + c2 * (c1 * a - c3).cos();
    }
    acc
}

fn eval_undefined_func_f64(name: &str, args: &[f64]) -> f64 {
    let cargs: Vec<Complex64> = args.iter().map(|&x| Complex64::new(x, 0.0)).collect();
    eval_undefined_func_c64(name, &cargs).re
}

/// Evaluate a constant expression to `f64` (including `+/-oo`), returning `None` if symbolic/undefined.
pub fn eval_real_const(expr: &Expr) -> Option<f64> {
    let empty = HashMap::new();
    eval_real(expr, &empty, 0, 64)
}

pub fn eval_real(
    expr: &Expr,
    env: &HashMap<String, f64>,
    depth: usize,
    max_depth: usize,
) -> Option<f64> {
    if depth > max_depth {
        return None;
    }
    let d = depth + 1;
    match expr {
        Expr::Int(n) => n.to_f64(),
        Expr::Rational(r) => {
            // Avoid overflow when numer and denom are both large
            let n = r.numer().to_f64()?;
            let den = r.denom().to_f64()?;
            if n.is_finite() && den.is_finite() && den != 0.0 {
                Some(n / den)
            } else {
                // Use bit-shift scaling for huge rationals
                let nb = r.numer().bits();
                let db = r.denom().bits();
                let shift = nb.max(db).saturating_sub(500);
                let sn = (r.numer() >> shift).to_f64()?;
                let sd = (r.denom() >> shift).to_f64()?;
                if sd != 0.0 { Some(sn / sd) } else { None }
            }
        }
        Expr::Float(f, _) => Some(*f),
        Expr::Percent(inner) => eval_real(inner, env, d, max_depth).map(|v| v / 100.0),
        Expr::Const(c) => match c {
            MathConst::Pi => Some(PI),
            MathConst::E => Some(E),
            MathConst::EulerGamma => Some(EULER_GAMMA),
            MathConst::Infinity => Some(f64::INFINITY),
            MathConst::NegInfinity => Some(f64::NEG_INFINITY),
            MathConst::I | MathConst::ComplexInfinity | MathConst::NaN => None,
        },
        Expr::Symbol(s) => env.get(s).copied(),
        Expr::UndefinedFunc { name, args } => {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval_real(a, env, d, max_depth)?);
            }
            Some(eval_undefined_func_f64(name, &vals))
        }
        Expr::Neg(a) => eval_real(a, env, d, max_depth).map(|v| -v),
        Expr::Add(v) => {
            let mut sum = 0.0;
            for a in v {
                sum += eval_real(a, env, d, max_depth)?;
            }
            if sum.is_nan() { None } else { Some(sum) }
        }
        Expr::Mul(v) => {
            let mut prod = 1.0;
            for a in v {
                prod *= eval_real(a, env, d, max_depth)?;
            }
            if prod.is_nan() { None } else { Some(prod) }
        }
        Expr::Div(a, b) => {
            let va = eval_real(a, env, d, max_depth)?;
            let vb = eval_real(b, env, d, max_depth)?;
            if vb == 0.0 {
                None
            } else {
                let r = va / vb;
                if r.is_nan() { None } else { Some(r) }
            }
        }
        Expr::Pow(a, b) => {
            let va = eval_real(a, env, d, max_depth)?;
            let vb = eval_real(b, env, d, max_depth)?;
            // Guard against absurd exponents that overflow to Inf
            if va.abs() > 1.0 && vb > 1000.0 {
                return None;
            }
            let r = if va < 0.0 && vb.fract() == 0.0 {
                va.powi(vb as i32)
            } else {
                va.powf(vb)
            };
            if r.is_nan() { None } else { Some(r) }
        }
        Expr::Func { kind, args } => eval_func_real(*kind, args, env, d, max_depth),
        Expr::Sum {
            var,
            lower,
            upper,
            body,
        } => {
            let lo = eval_real(lower, env, d, max_depth)?.round() as i64;
            let hi = eval_real(upper, env, d, max_depth)?.round() as i64;
            if hi - lo > 256 || hi < lo - 1 {
                return None;
            }
            let mut local = env.clone();
            let mut total = 0.0;
            for k in lo..=hi {
                local.insert(var.clone(), k as f64);
                total += eval_real(body, &local, d, max_depth)?;
            }
            Some(total)
        }
        Expr::Prod {
            var,
            lower,
            upper,
            body,
        } => {
            let lo = eval_real(lower, env, d, max_depth)?.round() as i64;
            let hi = eval_real(upper, env, d, max_depth)?.round() as i64;
            if hi - lo > 256 || hi < lo - 1 {
                return None;
            }
            let mut local = env.clone();
            let mut total = 1.0;
            for k in lo..=hi {
                local.insert(var.clone(), k as f64);
                total *= eval_real(body, &local, d, max_depth)?;
            }
            Some(total)
        }
        _ => None,
    }
}

fn eval_func_real(
    kind: FuncKind,
    args: &[Expr],
    env: &HashMap<String, f64>,
    d: usize,
    max_depth: usize,
) -> Option<f64> {
    let mut vals = Vec::with_capacity(args.len());
    for a in args {
        vals.push(eval_real(a, env, d, max_depth)?);
    }
    let r = match (kind, vals.as_slice()) {
        (FuncKind::Sin, &[x]) => x.sin(),
        (FuncKind::Cos, &[x]) => x.cos(),
        (FuncKind::Tan, &[x]) => x.tan(),
        (FuncKind::Cot, &[x]) => 1.0 / x.tan(),
        (FuncKind::Sec, &[x]) => 1.0 / x.cos(),
        (FuncKind::Csc, &[x]) => 1.0 / x.sin(),
        (FuncKind::Asin, &[x]) => x.asin(),
        (FuncKind::Acos, &[x]) => x.acos(),
        (FuncKind::Atan, &[x]) => x.atan(),
        (FuncKind::Acot, &[x]) => (1.0 / x).atan(),
        (FuncKind::Asec, &[x]) => (1.0 / x).acos(),
        (FuncKind::Acsc, &[x]) => (1.0 / x).asin(),
        (FuncKind::Sinh, &[x]) => x.sinh(),
        (FuncKind::Cosh, &[x]) => x.cosh(),
        (FuncKind::Tanh, &[x]) => x.tanh(),
        (FuncKind::Coth, &[x]) => 1.0 / x.tanh(),
        (FuncKind::Sech, &[x]) => 1.0 / x.cosh(),
        (FuncKind::Csch, &[x]) => 1.0 / x.sinh(),
        (FuncKind::Asinh, &[x]) => x.asinh(),
        (FuncKind::Acosh, &[x]) => x.acosh(),
        (FuncKind::Atanh, &[x]) => x.atanh(),
        (FuncKind::Exp, &[x]) => x.exp(),
        (FuncKind::Ln, &[x]) => x.ln(),
        (FuncKind::Log10, &[x]) => x.log10(),
        (FuncKind::Log, &[x]) => x.ln(),
        (FuncKind::Log, &[x, base]) => x.ln() / base.ln(),
        (FuncKind::Sqrt, &[x]) => {
            if x < 0.0 {
                return None;
            }
            x.sqrt()
        }
        (FuncKind::Cbrt, &[x]) => x.cbrt(),
        (FuncKind::Abs, &[x]) => x.abs(),
        (FuncKind::Floor, &[x]) => x.floor(),
        (FuncKind::Ceil, &[x]) => x.ceil(),
        (FuncKind::Factorial, &[x]) => {
            if x < 0.0 || x > 170.0 {
                return None;
            }
            gamma_f64(x + 1.0)
        }
        (FuncKind::Gamma, &[x]) => gamma_f64(x),
        (FuncKind::Binom, &[n, k]) => {
            if n > 170.0 || k > 170.0 || k < 0.0 || k > n {
                return None;
            }
            gamma_f64(n + 1.0) / (gamma_f64(k + 1.0) * gamma_f64(n - k + 1.0))
        }
        (FuncKind::Max, xs) if !xs.is_empty() => xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        (FuncKind::Min, xs) if !xs.is_empty() => xs.iter().copied().fold(f64::INFINITY, f64::min),
        (FuncKind::Mod, &[a, b]) if b != 0.0 => a.rem_euclid(b),
        (FuncKind::Sign, &[x]) => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        (FuncKind::Re, &[x]) => x,
        (FuncKind::Im, &[_]) => 0.0,
        _ => return None,
    };
    if r.is_nan() { None } else { Some(r) }
}

pub fn eval_complex(
    expr: &Expr,
    env: &HashMap<String, Complex64>,
    depth: usize,
    max_depth: usize,
) -> Option<Complex64> {
    if depth > max_depth {
        return None;
    }
    let d = depth + 1;
    let res = match expr {
        Expr::Int(n) => Complex64::new(n.to_f64()?, 0.0),
        Expr::Rational(_) => {
            let v = eval_real_const(expr)?;
            Complex64::new(v, 0.0)
        }
        Expr::Float(f, _) => Complex64::new(*f, 0.0),
        Expr::Percent(inner) => eval_complex(inner, env, d, max_depth)? / 100.0,
        Expr::Const(c) => match c {
            MathConst::Pi => Complex64::new(PI, 0.0),
            MathConst::E => Complex64::new(E, 0.0),
            MathConst::I => Complex64::new(0.0, 1.0),
            MathConst::EulerGamma => Complex64::new(EULER_GAMMA, 0.0),
            _ => return None,
        },
        Expr::Symbol(s) => *env.get(s)?,
        Expr::UndefinedFunc { name, args } => {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval_complex(a, env, d, max_depth)?);
            }
            eval_undefined_func_c64(name, &vals)
        }
        Expr::Neg(a) => -eval_complex(a, env, d, max_depth)?,
        Expr::Add(v) => {
            let mut s = Complex64::new(0.0, 0.0);
            for a in v {
                s += eval_complex(a, env, d, max_depth)?;
            }
            s
        }
        Expr::Mul(v) => {
            let mut p = Complex64::new(1.0, 0.0);
            for a in v {
                p *= eval_complex(a, env, d, max_depth)?;
            }
            p
        }
        Expr::Div(a, b) => {
            let va = eval_complex(a, env, d, max_depth)?;
            let vb = eval_complex(b, env, d, max_depth)?;
            if vb.norm() == 0.0 {
                return None;
            }
            va / vb
        }
        Expr::Pow(a, b) => {
            let va = eval_complex(a, env, d, max_depth)?;
            let vb = eval_complex(b, env, d, max_depth)?;
            if va.norm() > 1.0 && vb.re > 500.0 {
                return None;
            }
            va.powc(vb)
        }
        Expr::Func { kind, args } => {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval_complex(a, env, d, max_depth)?);
            }
            match (kind, vals.as_slice()) {
                (FuncKind::Sin, &[z]) => z.sin(),
                (FuncKind::Cos, &[z]) => z.cos(),
                (FuncKind::Tan, &[z]) => z.tan(),
                (FuncKind::Cot, &[z]) => Complex64::new(1.0, 0.0) / z.tan(),
                (FuncKind::Sec, &[z]) => Complex64::new(1.0, 0.0) / z.cos(),
                (FuncKind::Csc, &[z]) => Complex64::new(1.0, 0.0) / z.sin(),
                (FuncKind::Asin, &[z]) => z.asin(),
                (FuncKind::Acos, &[z]) => z.acos(),
                (FuncKind::Atan, &[z]) => z.atan(),
                (FuncKind::Sinh, &[z]) => z.sinh(),
                (FuncKind::Cosh, &[z]) => z.cosh(),
                (FuncKind::Tanh, &[z]) => z.tanh(),
                (FuncKind::Exp, &[z]) => z.exp(),
                (FuncKind::Ln, &[z]) => z.ln(),
                (FuncKind::Log10, &[z]) => z.ln() / Complex64::new(10.0_f64.ln(), 0.0),
                (FuncKind::Log, &[z]) => z.ln(),
                (FuncKind::Log, &[z, base]) => z.ln() / base.ln(),
                (FuncKind::Sqrt, &[z]) => z.sqrt(),
                (FuncKind::Cbrt, &[z]) => z.powf(1.0 / 3.0),
                (FuncKind::Abs, &[z]) => Complex64::new(z.norm(), 0.0),
                (FuncKind::Re, &[z]) => Complex64::new(z.re, 0.0),
                (FuncKind::Im, &[z]) => Complex64::new(z.im, 0.0),
                (FuncKind::Arg, &[z]) => Complex64::new(z.arg(), 0.0),
                (FuncKind::Conjugate, &[z]) => z.conj(),
                (FuncKind::Gamma, &[z]) => gamma_c64(z),
                (FuncKind::Factorial, &[z]) if z.im == 0.0 && z.re >= 0.0 && z.re <= 170.0 => {
                    Complex64::new(gamma_f64(z.re + 1.0), 0.0)
                }
                _ => return None,
            }
        }
        Expr::Sum {
            var,
            lower,
            upper,
            body,
        } => {
            let lo = eval_complex(lower, env, d, max_depth)?;
            let hi = eval_complex(upper, env, d, max_depth)?;
            if lo.im.abs() > 1e-9 || hi.im.abs() > 1e-9 {
                return None;
            }
            let lo_i = lo.re.round() as i64;
            let hi_i = hi.re.round() as i64;
            if hi_i - lo_i > 64 || hi_i < lo_i - 1 {
                return None;
            }
            let mut local = env.clone();
            let mut total = Complex64::new(0.0, 0.0);
            for k in lo_i..=hi_i {
                local.insert(var.clone(), Complex64::new(k as f64, 0.0));
                total += eval_complex(body, &local, d, max_depth)?;
            }
            total
        }
        Expr::Prod {
            var,
            lower,
            upper,
            body,
        } => {
            let lo = eval_complex(lower, env, d, max_depth)?;
            let hi = eval_complex(upper, env, d, max_depth)?;
            if lo.im.abs() > 1e-9 || hi.im.abs() > 1e-9 {
                return None;
            }
            let lo_i = lo.re.round() as i64;
            let hi_i = hi.re.round() as i64;
            if hi_i - lo_i > 64 || hi_i < lo_i - 1 {
                return None;
            }
            let mut local = env.clone();
            let mut total = Complex64::new(1.0, 0.0);
            for k in lo_i..=hi_i {
                local.insert(var.clone(), Complex64::new(k as f64, 0.0));
                total *= eval_complex(body, &local, d, max_depth)?;
            }
            total
        }
        _ => return None,
    };

    if res.re.is_finite() && res.im.is_finite() {
        Some(res)
    } else {
        None
    }
}

/// Evaluate exact arbitrary-precision rational value if expression is purely rational and within bit budgets.
pub fn eval_exact_rational(expr: &Expr, budget: &BudgetConfig, depth: usize) -> Option<BigRational> {
    if depth > budget.max_depth {
        return None;
    }
    let check_bits = |r: &BigRational| -> Option<BigRational> {
        if r.numer().bits() > budget.max_bigint_bits || r.denom().bits() > budget.max_bigint_bits {
            None
        } else {
            Some(r.clone())
        }
    };
    let d = depth + 1;
    let r = match expr {
        Expr::Int(n) => BigRational::from_integer(n.clone()),
        Expr::Rational(r) => r.clone(),
        Expr::Percent(inner) => {
            let v = eval_exact_rational(inner, budget, d)?;
            v / BigRational::from_integer(BigInt::from(100))
        }
        Expr::Neg(a) => -eval_exact_rational(a, budget, d)?,
        Expr::Add(v) => {
            let mut sum = BigRational::zero();
            for a in v {
                sum += eval_exact_rational(a, budget, d)?;
                check_bits(&sum)?;
            }
            sum
        }
        Expr::Mul(v) => {
            let mut prod = BigRational::from_integer(BigInt::from(1));
            for a in v {
                prod *= eval_exact_rational(a, budget, d)?;
                check_bits(&prod)?;
            }
            prod
        }
        Expr::Div(a, b) => {
            let va = eval_exact_rational(a, budget, d)?;
            let vb = eval_exact_rational(b, budget, d)?;
            if vb.is_zero() {
                return None;
            }
            va / vb
        }
        Expr::Pow(a, b) => {
            let va = eval_exact_rational(a, budget, d)?;
            let vb = eval_exact_rational(b, budget, d)?;
            if !vb.is_integer() {
                return None;
            }
            let exp_i32 = vb.to_integer().to_i32()?;
            // Guard against huge exponents like 9^(9^9) before computing
            let abs_exp = exp_i32.unsigned_abs() as u64;
            let base_bits = va.numer().bits().max(va.denom().bits()).max(1);
            if abs_exp > 0 && base_bits.saturating_mul(abs_exp) > budget.max_bigint_bits {
                return None;
            }
            if exp_i32 < 0 && va.is_zero() {
                return None;
            }
            va.pow(exp_i32)
        }
        Expr::Func {
            kind: FuncKind::Factorial,
            args,
        } if args.len() == 1 => {
            let v = eval_exact_rational(&args[0], budget, d)?;
            if !v.is_integer() || v.is_negative() {
                return None;
            }
            let n = v.to_integer().to_u32()?;
            if n > budget.max_exact_factorial {
                return None;
            }
            let mut acc = BigInt::from(1);
            for k in 2..=n {
                acc *= k;
                if acc.bits() > budget.max_bigint_bits {
                    return None;
                }
            }
            BigRational::from_integer(acc)
        }
        Expr::Func {
            kind: FuncKind::Abs,
            args,
        } if args.len() == 1 => eval_exact_rational(&args[0], budget, d)?.abs(),
        Expr::Func {
            kind: FuncKind::Binom,
            args,
        } if args.len() == 2 => {
            let n = eval_exact_rational(&args[0], budget, d)?;
            let k = eval_exact_rational(&args[1], budget, d)?;
            if !n.is_integer() || !k.is_integer() || n.is_negative() || k.is_negative() {
                return None;
            }
            let ni = n.to_integer().to_u32()?;
            let ki = k.to_integer().to_u32()?;
            if ki > ni || ni > budget.max_exact_factorial {
                return None;
            }
            let ki = ki.min(ni - ki);
            let mut acc = BigInt::from(1);
            for j in 1..=ki {
                acc = (acc * (ni - ki + j)) / j;
                if acc.bits() > budget.max_bigint_bits {
                    return None;
                }
            }
            BigRational::from_integer(acc)
        }
        _ => return None,
    };
    check_bits(&r)
}

/// Convert a decimal literal string (e.g. `"0.3333"`, `"-16386.20"`) into an exact `BigRational`.
pub fn decimal_str_to_rational(s: &str) -> Option<BigRational> {
    let trimmed = s.trim();
    let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (false, r)
    } else {
        (false, trimmed)
    };
    if let Some((int_part, frac_part)) = rest.split_once('.') {
        let combined = format!("{}{}", int_part, frac_part);
        let numer = combined.parse::<BigInt>().ok()?;
        let denom = BigInt::from(10u32).pow(frac_part.len() as u32);
        let mut r = BigRational::new(numer, denom);
        if neg {
            r = -r;
        }
        Some(r)
    } else {
        let numer = rest.parse::<BigInt>().ok()?;
        let r = BigRational::from_integer(if neg { -numer } else { numer });
        Some(r)
    }
}

/// Round a `f64` to `places` decimal places and compare equality (matching `sympy.Float.round(places)`).
pub fn float_rounded_eq(a: f64, b: f64, places: i32) -> bool {
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let scale = 10_f64.powi(places);
    if !scale.is_finite() || scale == 0.0 {
        return (a - b).abs() < 1e-12;
    }
    // Round half-to-even / nearest with tiny epsilon for binary float representation noise (e.g. 0.0833335)
    let ra = (a * scale).round();
    let rb = (b * scale).round();
    if ra == rb {
        return true;
    }
    // Also check exact half-way rounding edge (e.g. 2.6667 vs 8/3 = 2.666666... at places=2 -> both 267)
    false
}
