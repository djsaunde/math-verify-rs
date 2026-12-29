//! Exact rational evaluation, high-speed real/complex numerical probing, and decimal rounding.

use crate::ast::{Expr, FuncKind, LimitDir, MathConst};
use crate::config::{BudgetConfig, EvalBudget};
use num_bigint::BigInt;
use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use std::collections::HashMap;
use std::f64::consts::{E, PI};

pub const EULER_GAMMA: f64 = 0.57721566490153286060651209008240243;

/// Compute `ln(Gamma(x))` for real `x >= 0.5` via Lanczos approximation in log space (zero overflow!).
fn ln_gamma_pos_f64(x: f64) -> f64 {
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
    if a <= 0.0 {
        return f64::NAN;
    }
    let t = z + G + 0.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + a.ln()
}

/// Compute Lanczos approximation of the Gamma function for real `x` entirely in signed log space
/// (eliminates intermediate overflow in both direct evaluation and reflection `Gamma(-171.5)`!).
pub fn gamma_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x <= 0.0 && x.fract() == 0.0 {
        return f64::NAN;
    }
    if x < 0.5 {
        let sin_px = (PI * x).sin();
        if sin_px == 0.0 {
            return f64::NAN;
        }
        let ln_abs = PI.ln() - sin_px.abs().ln() - ln_gamma_pos_f64(1.0 - x);
        let mag = ln_abs.exp();
        return if sin_px < 0.0 { -mag } else { mag };
    }
    ln_gamma_pos_f64(x).exp()
}

/// Complex Gamma via Lanczos approximation in log space (with negative-integer pole rejection!).
pub fn gamma_c64(z: Complex64) -> Complex64 {
    if !z.re.is_finite() || !z.im.is_finite() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    // Reject poles at z = 0, -1, -2, ... where real Gamma is undefined
    if z.im == 0.0 && z.re <= 0.0 && z.re.fract() == 0.0 {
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
    let log_gamma = Complex64::new(0.5 * (2.0 * PI).ln(), 0.0)
        + (zm1 + Complex64::new(0.5, 0.0)) * t.ln()
        - t
        + a.ln();
    log_gamma.exp()
}

/// Deterministic smooth test oracle for undefined functions `f(x)`, `F_{k}`, etc.
/// Uses nonlinear cross-argument coupling so separable identities like `f(x,y)+f(0,0) == f(x,0)+f(0,y)` fail (P1-08).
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
    let mut coupled = Complex64::new(seed(5), 0.0);
    for (idx, &a) in args.iter().enumerate() {
        let c1 = Complex64::new(seed((idx as u32 + 1) * 7), 0.0);
        let c2 = Complex64::new(seed((idx as u32 + 1) * 13), 0.0);
        let c3 = Complex64::new(seed((idx as u32 + 1) * 19), 0.0);
        // Unbounded smooth linear+trig mix so unary `f(x)` is NOT globally bounded (rejects `max(6, f(x)) == 6`)!
        acc += Complex64::new(11.3, 0.0) * c1 * (c2 * a + c3).sin()
            + Complex64::new(7.9, 0.0) * c2 * (c1 * a - c3).cos()
            + Complex64::new(1.73, 0.0) * c3 * a;
        // Nonlinear cross-argument mixing prevents additive separability across arguments
        coupled = (coupled * (a + c3) + c1).sin() + c2 * a;
    }
    if args.len() >= 2 {
        acc += Complex64::new(0.618, 0.0) * coupled;
    }
    acc
}

fn eval_undefined_func_f64(name: &str, args: &[f64]) -> f64 {
    let cargs: Vec<Complex64> = args.iter().map(|&x| Complex64::new(x, 0.0)).collect();
    eval_undefined_func_c64(name, &cargs).re
}

/// Convert an arbitrary-precision `BigRational` to `f64` accurately even when numerator/denominator
/// individually overflow `f64` (e.g. `(2^600 + 1) / 2^1200`, fixes P2-04).
fn rational_to_f64(r: &BigRational) -> Option<f64> {
    if r.is_zero() {
        return Some(0.0);
    }
    let n = r.numer().to_f64();
    let d = r.denom().to_f64();
    if let (Some(nf), Some(df)) = (n, d) {
        if nf.is_finite() && df.is_finite() && df != 0.0 {
            let q = nf / df;
            return if q.is_finite() { Some(q) } else { None };
        }
    }
    // Independently normalize numerator and denominator to ~60 significant bits
    let nb = r.numer().bits();
    let db = r.denom().bits();
    let n_shift = nb.saturating_sub(60);
    let d_shift = db.saturating_sub(60);
    let sn = (r.numer() >> n_shift).to_f64()?;
    let sd = (r.denom() >> d_shift).to_f64()?;
    if sd == 0.0 || !sn.is_finite() || !sd.is_finite() {
        return None;
    }
    let exp_diff = (n_shift as i64) - (d_shift as i64);
    if !(-1074..=1023).contains(&exp_diff) {
        return None;
    }
    let scaled = (sn / sd) * 2.0_f64.powi(exp_diff as i32);
    if scaled.is_finite() {
        Some(scaled)
    } else {
        None
    }
}

/// Safe power `va^vb` in `f64`, guarding overflow and avoiding saturating `vb as i32` (P2-03).
fn safe_pow_f64(va: f64, vb: f64) -> Option<f64> {
    if !va.is_finite() || !vb.is_finite() {
        return None;
    }
    if va == 0.0 {
        if vb > 0.0 {
            return Some(0.0);
        } else if vb == 0.0 {
            return Some(1.0);
        } else {
            return None;
        }
    }
    if va.abs() > 0.0 && vb * va.abs().ln() > 700.0 {
        return None;
    }
    let r = if va < 0.0 {
        if vb.fract() != 0.0 {
            return None;
        }
        // Only exact integer exponents representable cleanly in f64 (< 2^52) have well-defined parity
        if vb.abs() >= 4_503_599_627_370_496.0 {
            return None;
        }
        let mag = va.abs().powf(vb);
        if !mag.is_finite() {
            return None;
        }
        if (vb % 2.0) == 0.0 {
            mag
        } else {
            -mag
        }
    } else {
        va.powf(vb)
    };
    if r.is_finite() { Some(r) } else { None }
}

/// Safe sum/prod integer loop bounds check in `i128` (fixes P0-05 signed overflow).
fn checked_loop_bounds(lo: f64, hi: f64, max_iters: i128) -> Option<(i64, i64)> {
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    if lo.abs() > 1e15 || hi.abs() > 1e15 {
        return None;
    }
    if (lo - lo.round()).abs() > 1e-9 || (hi - hi.round()).abs() > 1e-9 {
        return None;
    }
    let lo_i = lo.round() as i64;
    let hi_i = hi.round() as i64;
    let count = i128::from(hi_i) - i128::from(lo_i) + 1;
    if !(0..=max_iters).contains(&count) {
        return None;
    }
    Some((lo_i, hi_i))
}

/// Evaluate a constant expression to `f64` (including `+/-oo`), returning `None` if symbolic/undefined.
pub fn eval_real_const(expr: &Expr) -> Option<f64> {
    let empty = HashMap::new();
    let mut budget = EvalBudget::unlimited_steps(50_000);
    eval_real_budgeted(expr, &empty, 0, 64, &mut budget)
}

pub fn eval_real_const_budgeted(
    expr: &Expr,
    max_depth: usize,
    budget: &mut EvalBudget,
) -> Option<f64> {
    let empty = HashMap::new();
    eval_real_budgeted(expr, &empty, 0, max_depth, budget)
}

/// Extract the exponent `u` from `exp(u)` or `exp(u)^k` (`u * k`) so products like
/// `exp(-800) * exp(400)^2` combine exponents before overflowing/underflowing.
fn extract_exp_exponent(expr: &Expr) -> Option<Expr> {
    match expr {
        Expr::Func {
            kind: FuncKind::Exp,
            args,
        } if args.len() == 1 => Some(args[0].clone()),
        Expr::Pow(base, exp) => {
            if let Expr::Func {
                kind: FuncKind::Exp,
                args,
            } = base.as_ref()
            {
                if args.len() == 1 {
                    return Some(Expr::Mul(vec![args[0].clone(), (**exp).clone()]));
                }
            }
            None
        }
        _ => None,
    }
}

/// Complex-safe `extract_exp_exponent`: only combines `exp(u)^k` when `k` is a proven integer
/// (so `(exp(2*pi*i))^(1/2)` keeps its principal branch `1`, not `exp(pi*i) = -1`!).
fn extract_exp_exponent_complex(expr: &Expr) -> Option<Expr> {
    match expr {
        Expr::Func {
            kind: FuncKind::Exp,
            args,
        } if args.len() == 1 => Some(args[0].clone()),
        Expr::Pow(base, exp) => {
            if let Expr::Func {
                kind: FuncKind::Exp,
                args,
            } = base.as_ref()
            {
                if args.len() == 1 && matches!(exp.as_ref(), Expr::Int(_)) {
                    return Some(Expr::Mul(vec![args[0].clone(), (**exp).clone()]));
                }
            }
            None
        }
        _ => None,
    }
}

pub fn eval_real(
    expr: &Expr,
    env: &HashMap<String, f64>,
    depth: usize,
    max_depth: usize,
) -> Option<f64> {
    let mut budget = EvalBudget::unlimited_steps(50_000);
    eval_real_budgeted(expr, env, depth, max_depth, &mut budget)
}

pub fn eval_real_budgeted(
    expr: &Expr,
    env: &HashMap<String, f64>,
    depth: usize,
    max_depth: usize,
    budget: &mut EvalBudget,
) -> Option<f64> {
    if depth > max_depth || depth == usize::MAX || !budget.tick() {
        return None;
    }
    let d = depth + 1;
    match expr {
        Expr::Int(n) => {
            let v = n.to_f64()?;
            if v.is_finite() { Some(v) } else { None }
        }
        Expr::Rational(r) => rational_to_f64(r),
        Expr::Float(f, _) => {
            if f.is_finite() { Some(*f) } else { None }
        }
        Expr::Percent(inner) => eval_real_budgeted(inner, env, d, max_depth, budget).map(|v| v / 100.0),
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
                vals.push(eval_real_budgeted(a, env, d, max_depth, budget)?);
            }
            Some(eval_undefined_func_f64(name, &vals))
        }
        Expr::Neg(a) => eval_real_budgeted(a, env, d, max_depth, budget).map(|v| -v),
        Expr::Add(v) => {
            let mut sum = 0.0;
            let mut had_inf = false;
            for a in v {
                let x = eval_real_budgeted(a, env, d, max_depth, budget)?;
                if x.is_infinite() {
                    had_inf = true;
                }
                sum += x;
            }
            if sum.is_nan() || (!had_inf && !sum.is_finite()) {
                if !had_inf && sum.is_infinite() {
                    budget.overflowed = true;
                }
                None
            } else {
                Some(sum)
            }
        }
        Expr::Mul(v) => {
            // Combine `exp(a) * exp(b)^k` exponents in log space so `exp(-800) * exp(400)^2` = `1`
            // instead of silently underflowing `exp(-800)` to `0.0`!
            let mut prod = 1.0;
            let mut exp_sum = 0.0;
            let mut has_exp = false;
            let mut had_inf = false;
            for a in v {
                if let Some(e_expr) = extract_exp_exponent(a) {
                    let e_arg = eval_real_budgeted(&e_expr, env, d, max_depth, budget)?;
                    exp_sum += e_arg;
                    has_exp = true;
                    continue;
                }
                let x = eval_real_budgeted(a, env, d, max_depth, budget)?;
                if x.is_infinite() {
                    had_inf = true;
                }
                prod *= x;
            }
            if has_exp {
                let ev = exp_sum.exp();
                if ev.is_infinite() && !exp_sum.is_infinite() {
                    budget.overflowed = true;
                    return None;
                }
                prod *= ev;
            }
            if prod.is_nan() || (!had_inf && !prod.is_finite()) {
                if !had_inf && prod.is_infinite() {
                    budget.overflowed = true;
                }
                None
            } else {
                Some(prod)
            }
        }
        Expr::Div(a, b) => {
            // Avoid spurious `inf / inf` overflow on `sinh(u) / cosh(u)` (exact identity `tanh(u)`!)
            if let (
                Expr::Func {
                    kind: FuncKind::Sinh,
                    args: a_args,
                },
                Expr::Func {
                    kind: FuncKind::Cosh,
                    args: b_args,
                },
            ) = (a.as_ref(), b.as_ref())
            {
                if a_args.len() == 1 && b_args.len() == 1 && a_args[0] == b_args[0] {
                    let u = eval_real_budgeted(&a_args[0], env, d, max_depth, budget)?;
                    let t = u.tanh();
                    return if t.is_finite() { Some(t) } else { None };
                }
            }
            let va = eval_real_budgeted(a, env, d, max_depth, budget)?;
            let vb = eval_real_budgeted(b, env, d, max_depth, budget)?;
            if vb == 0.0 {
                None
            } else {
                let r = va / vb;
                if r.is_nan() || (!va.is_infinite() && !vb.is_infinite() && !r.is_finite()) {
                    if !va.is_infinite() && !vb.is_infinite() && r.is_infinite() {
                        budget.overflowed = true;
                    }
                    None
                } else {
                    Some(r)
                }
            }
        }
        Expr::Pow(a, b) => {
            let va = eval_real_budgeted(a, env, d, max_depth, budget)?;
            let vb = eval_real_budgeted(b, env, d, max_depth, budget)?;
            let res = safe_pow_f64(va, vb);
            // Only flag `overflowed` when the power is real-domain valid (positive base or integer exp)
            // and overflows for either `|va| > 1, vb > 0` or `0 < |va| < 1, vb < 0`!
            if res.is_none()
                && va.is_finite()
                && vb.is_finite()
                && (va > 0.0 || (va < 0.0 && vb.fract() == 0.0))
            {
                let mag = va.abs();
                if ((mag > 1.0 && vb > 0.0) || (mag > 0.0 && mag < 1.0 && vb < 0.0))
                    && mag.powf(vb).is_infinite()
                {
                    budget.overflowed = true;
                }
            }
            res
        }
        Expr::Func { kind, args } => eval_func_real(*kind, args, env, d, max_depth, budget),
        Expr::Sum {
            var,
            lower,
            upper,
            body,
        } => {
            let lo_f = eval_real_budgeted(lower, env, d, max_depth, budget)?;
            let hi_f = eval_real_budgeted(upper, env, d, max_depth, budget)?;
            let (lo, hi) = checked_loop_bounds(lo_f, hi_f, 256)?;
            let mut local = env.clone();
            let mut total = 0.0;
            for k in lo..=hi {
                if !budget.tick() {
                    return None;
                }
                local.insert(var.clone(), k as f64);
                total += eval_real_budgeted(body, &local, d, max_depth, budget)?;
                if !total.is_finite() {
                    return None;
                }
            }
            Some(total)
        }
        Expr::Prod {
            var,
            lower,
            upper,
            body,
        } => {
            let lo_f = eval_real_budgeted(lower, env, d, max_depth, budget)?;
            let hi_f = eval_real_budgeted(upper, env, d, max_depth, budget)?;
            let (lo, hi) = checked_loop_bounds(lo_f, hi_f, 256)?;
            let mut local = env.clone();
            let mut total = 1.0;
            for k in lo..=hi {
                if !budget.tick() {
                    return None;
                }
                local.insert(var.clone(), k as f64);
                total *= eval_real_budgeted(body, &local, d, max_depth, budget)?;
                if !total.is_finite() {
                    return None;
                }
            }
            Some(total)
        }
        Expr::Derivative { var, order, body } => {
            eval_derivative_real_budgeted(body, var, *order, env, d, max_depth, budget)
        }
        Expr::Integral {
            var,
            lower: Some(lo),
            upper: Some(hi),
            body,
        } => {
            let vname = Expr::resolved_integral_var(var, body).unwrap_or_else(|| "x".to_string());
            eval_definite_integral_real_budgeted(body, &vname, lo, hi, env, d, max_depth, budget)
        }
        Expr::Limit {
            var,
            point,
            dir,
            body,
        } => eval_limit_real_budgeted(body, var, point, *dir, env, d, max_depth, budget),
        _ => None,
    }
}

fn eval_func_real(
    kind: FuncKind,
    args: &[Expr],
    env: &HashMap<String, f64>,
    d: usize,
    max_depth: usize,
    budget: &mut EvalBudget,
) -> Option<f64> {
    // Handle `sign(exp(u))` before `exp(u)` can underflow to `0.0` (`sign(exp(-800)) == 1`, not `0`!)
    if kind == FuncKind::Sign && args.len() == 1 {
        if let Some(u_expr) = extract_exp_exponent(&args[0]) {
            let uv = eval_real_budgeted(&u_expr, env, d, max_depth, budget)?;
            if uv.is_finite() {
                return Some(1.0);
            }
        }
    }
    let mut vals = Vec::with_capacity(args.len());
    for a in args {
        let v = eval_real_budgeted(a, env, d, max_depth, budget)?;
        if !v.is_finite() {
            return None;
        }
        vals.push(v);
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
        (FuncKind::Ln, &[x]) => {
            if x <= 0.0 {
                return None;
            }
            x.ln()
        }
        (FuncKind::Log10, &[x]) => {
            if x <= 0.0 {
                return None;
            }
            x.log10()
        }
        (FuncKind::Log, &[x]) => {
            if x <= 0.0 {
                return None;
            }
            x.ln()
        }
        (FuncKind::Log, &[x, base]) => {
            if x <= 0.0 || base <= 0.0 || (base - 1.0).abs() < 1e-15 {
                return None;
            }
            x.ln() / base.ln()
        }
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
    // Reject floating-point overflow to +/-inf as inconclusive rather than mathematical infinity (P2-05)
    if r.is_finite() {
        Some(r)
    } else {
        if r.is_infinite() {
            budget.overflowed = true;
        }
        None
    }
}

pub fn eval_complex(
    expr: &Expr,
    env: &HashMap<String, Complex64>,
    depth: usize,
    max_depth: usize,
) -> Option<Complex64> {
    let mut budget = EvalBudget::unlimited_steps(50_000);
    eval_complex_budgeted(expr, env, depth, max_depth, &mut budget)
}

pub fn eval_complex_budgeted(
    expr: &Expr,
    env: &HashMap<String, Complex64>,
    depth: usize,
    max_depth: usize,
    budget: &mut EvalBudget,
) -> Option<Complex64> {
    if depth > max_depth || depth == usize::MAX || !budget.tick() {
        return None;
    }
    let d = depth + 1;
    let res = match expr {
        Expr::Int(n) => {
            let v = n.to_f64()?;
            if !v.is_finite() {
                return None;
            }
            Complex64::new(v, 0.0)
        }
        Expr::Rational(r) => Complex64::new(rational_to_f64(r)?, 0.0),
        Expr::Float(f, _) => {
            if !f.is_finite() {
                return None;
            }
            Complex64::new(*f, 0.0)
        }
        Expr::Percent(inner) => eval_complex_budgeted(inner, env, d, max_depth, budget)? / 100.0,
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
                vals.push(eval_complex_budgeted(a, env, d, max_depth, budget)?);
            }
            eval_undefined_func_c64(name, &vals)
        }
        Expr::Neg(a) => -eval_complex_budgeted(a, env, d, max_depth, budget)?,
        Expr::Add(v) => {
            let mut s = Complex64::new(0.0, 0.0);
            for a in v {
                s += eval_complex_budgeted(a, env, d, max_depth, budget)?;
            }
            s
        }
        Expr::Mul(v) => {
            let mut p = Complex64::new(1.0, 0.0);
            let mut exp_sum = Complex64::new(0.0, 0.0);
            let mut has_exp = false;
            for a in v {
                if let Some(e_expr) = extract_exp_exponent_complex(a) {
                    exp_sum += eval_complex_budgeted(&e_expr, env, d, max_depth, budget)?;
                    has_exp = true;
                    continue;
                }
                p *= eval_complex_budgeted(a, env, d, max_depth, budget)?;
            }
            if has_exp {
                let ev = exp_sum.exp();
                if !ev.re.is_finite() || !ev.im.is_finite() {
                    return None;
                }
                p *= ev;
            }
            p
        }
        Expr::Div(a, b) => {
            let va = eval_complex_budgeted(a, env, d, max_depth, budget)?;
            let vb = eval_complex_budgeted(b, env, d, max_depth, budget)?;
            if vb.norm() == 0.0 {
                return None;
            }
            va / vb
        }
        Expr::Pow(a, b) => {
            let va = eval_complex_budgeted(a, env, d, max_depth, budget)?;
            let vb = eval_complex_budgeted(b, env, d, max_depth, budget)?;
            if va.norm() > 1.0 && vb.re > 500.0 {
                return None;
            }
            va.powc(vb)
        }
        Expr::Func { kind, args } => {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval_complex_budgeted(a, env, d, max_depth, budget)?);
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
                (FuncKind::Ln, &[z]) => {
                    if z.norm() == 0.0 {
                        return None;
                    }
                    z.ln()
                }
                (FuncKind::Log10, &[z]) => {
                    if z.norm() == 0.0 {
                        return None;
                    }
                    z.ln() / Complex64::new(10.0_f64.ln(), 0.0)
                }
                (FuncKind::Log, &[z]) => {
                    if z.norm() == 0.0 {
                        return None;
                    }
                    z.ln()
                }
                (FuncKind::Log, &[z, base]) => {
                    if z.norm() == 0.0 || base.norm() == 0.0 {
                        return None;
                    }
                    z.ln() / base.ln()
                }
                (FuncKind::Sqrt, &[z]) => z.sqrt(),
                // Preserve real cube root branch ONLY when imaginary part is exact zero (`cbrt(-1 + 1e-15i)` != `-1`!)
                (FuncKind::Cbrt, &[z]) => {
                    if z.im == 0.0 && z.re < 0.0 {
                        Complex64::new(z.re.cbrt(), 0.0)
                    } else {
                        z.powf(1.0 / 3.0)
                    }
                }
                (FuncKind::Abs, &[z]) => Complex64::new(z.norm(), 0.0),
                (FuncKind::Re, &[z]) => Complex64::new(z.re, 0.0),
                (FuncKind::Im, &[z]) => Complex64::new(z.im, 0.0),
                (FuncKind::Arg, &[z]) => {
                    if z.re == 0.0 && z.im == 0.0 {
                        return None;
                    }
                    Complex64::new(z.arg(), 0.0)
                }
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
            let lo = eval_complex_budgeted(lower, env, d, max_depth, budget)?;
            let hi = eval_complex_budgeted(upper, env, d, max_depth, budget)?;
            if lo.im.abs() > 1e-9 || hi.im.abs() > 1e-9 {
                return None;
            }
            let (lo_i, hi_i) = checked_loop_bounds(lo.re, hi.re, 64)?;
            let mut local = env.clone();
            let mut total = Complex64::new(0.0, 0.0);
            for k in lo_i..=hi_i {
                if !budget.tick() {
                    return None;
                }
                local.insert(var.clone(), Complex64::new(k as f64, 0.0));
                total += eval_complex_budgeted(body, &local, d, max_depth, budget)?;
            }
            total
        }
        Expr::Prod {
            var,
            lower,
            upper,
            body,
        } => {
            let lo = eval_complex_budgeted(lower, env, d, max_depth, budget)?;
            let hi = eval_complex_budgeted(upper, env, d, max_depth, budget)?;
            if lo.im.abs() > 1e-9 || hi.im.abs() > 1e-9 {
                return None;
            }
            let (lo_i, hi_i) = checked_loop_bounds(lo.re, hi.re, 64)?;
            let mut local = env.clone();
            let mut total = Complex64::new(1.0, 0.0);
            for k in lo_i..=hi_i {
                if !budget.tick() {
                    return None;
                }
                local.insert(var.clone(), Complex64::new(k as f64, 0.0));
                total *= eval_complex_budgeted(body, &local, d, max_depth, budget)?;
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
    let d = depth.checked_add(1)?;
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
            if exp_i32 == 0 {
                return Some(BigRational::from_integer(BigInt::from(1)));
            }
            if exp_i32 < 0 && va.is_zero() {
                return None;
            }
            let abs_exp = exp_i32.unsigned_abs();
            let (base_num, base_den) = if exp_i32 > 0 {
                (va.numer().clone(), va.denom().clone())
            } else {
                (va.denom().clone(), va.numer().clone())
            };
            let num = pow_bigint_bounded(base_num, abs_exp, budget.max_bigint_bits)?;
            let den = pow_bigint_bounded(base_den, abs_exp, budget.max_bigint_bits)?;
            BigRational::new(num, den)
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
            kind: FuncKind::Floor,
            args,
        } if args.len() == 1 => eval_exact_rational(&args[0], budget, d)?.floor(),
        Expr::Func {
            kind: FuncKind::Ceil,
            args,
        } if args.len() == 1 => eval_exact_rational(&args[0], budget, d)?.ceil(),
        Expr::Func {
            kind: FuncKind::Sign,
            args,
        } if args.len() == 1 => {
            let v = eval_exact_rational(&args[0], budget, d)?;
            BigRational::from_integer(BigInt::from(if v.is_positive() {
                1
            } else if v.is_negative() {
                -1
            } else {
                0
            }))
        }
        Expr::Func {
            kind: FuncKind::Mod,
            args,
        } if args.len() == 2 => {
            let a = eval_exact_rational(&args[0], budget, d)?;
            let b = eval_exact_rational(&args[1], budget, d)?;
            if b.is_zero() {
                return None;
            }
            // Euclidean modulo matching `f64::rem_euclid` (`5 mod -3 == 2`, `-5 mod 3 == 1`)!
            let abs_b = b.abs();
            let q = (&a / &abs_b).floor();
            a - q * abs_b
        }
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

/// Convert a decimal or scientific-notation literal string (e.g. `"0.3333"`, `"-16386.20"`, `"1.5e-3"`) into an exact `BigRational`.
pub fn decimal_str_to_rational(s: &str) -> Option<BigRational> {
    let trimmed = s.trim();
    let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (false, r)
    } else {
        (false, trimmed)
    };
    let (mantissa, exp10): (&str, i32) = if let Some(pos) = rest.find(['e', 'E']) {
        let e: i32 = rest[pos + 1..].parse().ok()?;
        // Avoid `i32::MIN.abs()` overflow (P0-06)
        if !(-200..=200).contains(&e) {
            return None;
        }
        (&rest[..pos], e)
    } else {
        (rest, 0)
    };
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let combined = format!("{}{}", int_part, frac_part);
    if combined.is_empty() || combined.len() > 256 {
        return None;
    }
    let numer = combined.parse::<BigInt>().ok()?;
    let net_exp = exp10.checked_sub(frac_part.len() as i32)?;
    if !(-300..=300).contains(&net_exp) {
        return None;
    }
    let mut r = if net_exp >= 0 {
        BigRational::from_integer(numer * BigInt::from(10u32).pow(net_exp as u32))
    } else {
        BigRational::new(numer, BigInt::from(10u32).pow((-net_exp) as u32))
    };
    if neg {
        r = -r;
    }
    Some(r)
}

/// Exact first-order forward-mode dual number `(value, derivative)`.
#[derive(Debug, Clone, Copy)]
struct Dual {
    v: f64,
    d: f64,
}

impl Dual {
    fn constant(v: f64) -> Self {
        Self { v, d: 0.0 }
    }
    fn var(v: f64) -> Self {
        Self { v, d: 1.0 }
    }
    fn is_finite(self) -> bool {
        self.v.is_finite() && self.d.is_finite()
    }
}

/// Distinguish nondifferentiability / domain errors from unsupported operators (P1-14).
#[derive(Debug, Clone, Copy)]
enum DualEval {
    Ok(Dual),
    NonDiff,
    Unsupported,
}

macro_rules! try_dual {
    ($e:expr) => {
        match $e {
            DualEval::Ok(val) => val,
            DualEval::NonDiff => return DualEval::NonDiff,
            DualEval::Unsupported => return DualEval::Unsupported,
        }
    };
}

fn eval_dual_budgeted(
    expr: &Expr,
    diff_var: &str,
    env: &HashMap<String, f64>,
    depth: usize,
    max_depth: usize,
    budget: &mut EvalBudget,
) -> DualEval {
    if depth > max_depth || !budget.tick() {
        return DualEval::NonDiff;
    }
    let d = depth + 1;
    let res = match expr {
        Expr::Int(n) => match n.to_f64().filter(|v| v.is_finite()) {
            Some(v) => Dual::constant(v),
            None => return DualEval::NonDiff,
        },
        Expr::Rational(r) => match rational_to_f64(r) {
            Some(v) => Dual::constant(v),
            None => return DualEval::NonDiff,
        },
        Expr::Float(f, _) => {
            if f.is_finite() {
                Dual::constant(*f)
            } else {
                return DualEval::NonDiff;
            }
        }
        Expr::Percent(inner) => {
            let a = try_dual!(eval_dual_budgeted(inner, diff_var, env, d, max_depth, budget));
            Dual {
                v: a.v / 100.0,
                d: a.d / 100.0,
            }
        }
        Expr::Const(c) => match c {
            MathConst::Pi => Dual::constant(PI),
            MathConst::E => Dual::constant(E),
            MathConst::EulerGamma => Dual::constant(EULER_GAMMA),
            _ => return DualEval::NonDiff,
        },
        Expr::Symbol(s) => {
            let Some(&val) = env.get(s) else {
                return DualEval::NonDiff;
            };
            if s == diff_var {
                Dual::var(val)
            } else {
                Dual::constant(val)
            }
        }
        Expr::Neg(a) => {
            let a = try_dual!(eval_dual_budgeted(a, diff_var, env, d, max_depth, budget));
            Dual { v: -a.v, d: -a.d }
        }
        Expr::Add(terms) => {
            let mut acc = Dual::constant(0.0);
            for t in terms {
                let a = try_dual!(eval_dual_budgeted(t, diff_var, env, d, max_depth, budget));
                acc.v += a.v;
                acc.d += a.d;
            }
            acc
        }
        Expr::Mul(factors) => {
            let mut acc = Dual::constant(1.0);
            let mut exp_sum = Dual::constant(0.0);
            let mut has_exp = false;
            for f in factors {
                if let Some(e_expr) = extract_exp_exponent(f) {
                    let e_dual = try_dual!(eval_dual_budgeted(
                        &e_expr, diff_var, env, d, max_depth, budget
                    ));
                    exp_sum.v += e_dual.v;
                    exp_sum.d += e_dual.d;
                    has_exp = true;
                    continue;
                }
                let a = try_dual!(eval_dual_budgeted(f, diff_var, env, d, max_depth, budget));
                let nv = acc.v * a.v;
                let nd = acc.d * a.v + acc.v * a.d;
                acc = Dual { v: nv, d: nd };
            }
            if has_exp {
                let ev = exp_sum.v.exp();
                if !ev.is_finite() {
                    return DualEval::NonDiff;
                }
                let ed = Dual {
                    v: ev,
                    d: ev * exp_sum.d,
                };
                let nv = acc.v * ed.v;
                let nd = acc.d * ed.v + acc.v * ed.d;
                acc = Dual { v: nv, d: nd };
            }
            acc
        }
        Expr::Div(a, b) => {
            let u = try_dual!(eval_dual_budgeted(a, diff_var, env, d, max_depth, budget));
            let v = try_dual!(eval_dual_budgeted(b, diff_var, env, d, max_depth, budget));
            if v.v == 0.0 {
                return DualEval::NonDiff;
            }
            // Scaled quotient rule avoids `v.v * v.v` overflow (e.g. `d/dx((x/1e200)*1e200)`)!
            let q = u.v / v.v;
            let dq = (u.d - q * v.d) / v.v;
            Dual { v: q, d: dq }
        }
        Expr::Pow(a, b) => {
            let u = try_dual!(eval_dual_budgeted(a, diff_var, env, d, max_depth, budget));
            let v = try_dual!(eval_dual_budgeted(b, diff_var, env, d, max_depth, budget));
            if v.d == 0.0 {
                let Some(val) = safe_pow_f64(u.v, v.v) else {
                    return DualEval::NonDiff;
                };
                let deriv = if v.v == 0.0 {
                    0.0
                } else {
                    let Some(p) = safe_pow_f64(u.v, v.v - 1.0) else {
                        return DualEval::NonDiff;
                    };
                    v.v * p * u.d
                };
                Dual { v: val, d: deriv }
            } else if u.v > 0.0 {
                let Some(val) = safe_pow_f64(u.v, v.v) else {
                    return DualEval::NonDiff;
                };
                let deriv = val * (v.d * u.v.ln() + v.v * u.d / u.v);
                Dual { v: val, d: deriv }
            } else {
                return DualEval::NonDiff;
            }
        }
        Expr::Func {
            kind: FuncKind::Cbrt,
            args,
        } if args.len() == 1 => {
            // Check real-domain identity `cbrt(u^3) == u` BEFORE evaluating `u^3` (prevents overflow AND O(2^n) re-eval)!
            if let Expr::Pow(inner_base, inner_exp) = &args[0] {
                if matches!(inner_exp.as_ref(), Expr::Int(n) if *n == BigInt::from(3)) {
                    return eval_dual_budgeted(inner_base, diff_var, env, d, max_depth, budget);
                }
            }
            let u = try_dual!(eval_dual_budgeted(&args[0], diff_var, env, d, max_depth, budget));
            if u.v == 0.0 {
                return DualEval::NonDiff;
            }
            let cv = u.v.cbrt();
            Dual {
                v: cv,
                d: u.d / (3.0 * cv * cv),
            }
        }
        Expr::Func {
            kind: kind @ (FuncKind::Max | FuncKind::Min),
            args,
        } if !args.is_empty() => {
            // Cusp-aware dual evaluation for `max(...)` / `min(...)`: reject ties with differing slopes!
            let is_max = matches!(kind, FuncKind::Max);
            let mut best = try_dual!(eval_dual_budgeted(&args[0], diff_var, env, d, max_depth, budget));
            let mut tie_non_diff = false;
            for a in &args[1..] {
                let cur = try_dual!(eval_dual_budgeted(a, diff_var, env, d, max_depth, budget));
                let better = if is_max { cur.v > best.v } else { cur.v < best.v };
                if better {
                    best = cur;
                    tie_non_diff = false;
                } else if cur.v == best.v && cur.d != best.d {
                    tie_non_diff = true;
                }
            }
            if tie_non_diff {
                return DualEval::NonDiff;
            }
            best
        }
        Expr::Func { kind, args } if args.len() == 1 => {
            let u = try_dual!(eval_dual_budgeted(&args[0], diff_var, env, d, max_depth, budget));
            match kind {
                FuncKind::Sin => Dual {
                    v: u.v.sin(),
                    d: u.v.cos() * u.d,
                },
                FuncKind::Cos => Dual {
                    v: u.v.cos(),
                    d: -u.v.sin() * u.d,
                },
                FuncKind::Tan => {
                    let c = u.v.cos();
                    if c.abs() < 1e-15 {
                        return DualEval::NonDiff;
                    }
                    Dual {
                        v: u.v.tan(),
                        d: u.d / (c * c),
                    }
                }
                FuncKind::Cot => {
                    let s = u.v.sin();
                    if s.abs() < 1e-15 {
                        return DualEval::NonDiff;
                    }
                    Dual {
                        v: 1.0 / u.v.tan(),
                        d: -u.d / (s * s),
                    }
                }
                FuncKind::Sec => {
                    let c = u.v.cos();
                    if c.abs() < 1e-15 {
                        return DualEval::NonDiff;
                    }
                    let sec = 1.0 / c;
                    Dual {
                        v: sec,
                        d: sec * u.v.tan() * u.d,
                    }
                }
                FuncKind::Csc => {
                    let s = u.v.sin();
                    if s.abs() < 1e-15 {
                        return DualEval::NonDiff;
                    }
                    let csc = 1.0 / s;
                    Dual {
                        v: csc,
                        d: -csc * (1.0 / u.v.tan()) * u.d,
                    }
                }
                FuncKind::Asin => {
                    if u.v.abs() >= 1.0 {
                        return DualEval::NonDiff;
                    }
                    Dual {
                        v: u.v.asin(),
                        d: u.d / (1.0 - u.v * u.v).sqrt(),
                    }
                }
                FuncKind::Acos => {
                    if u.v.abs() >= 1.0 {
                        return DualEval::NonDiff;
                    }
                    Dual {
                        v: u.v.acos(),
                        d: -u.d / (1.0 - u.v * u.v).sqrt(),
                    }
                }
                FuncKind::Atan => {
                    // Overflow-safe `u.d / (1 + u.v^2)` when `|u.v| > 1e100`
                    let deriv = if u.v.abs() > 1e100 {
                        (u.d / u.v) / (u.v + 1.0 / u.v)
                    } else {
                        u.d / (1.0 + u.v * u.v)
                    };
                    Dual {
                        v: u.v.atan(),
                        d: deriv,
                    }
                }
                FuncKind::Sinh => Dual {
                    v: u.v.sinh(),
                    d: u.v.cosh() * u.d,
                },
                FuncKind::Cosh => Dual {
                    v: u.v.cosh(),
                    d: u.v.sinh() * u.d,
                },
                FuncKind::Tanh => {
                    let ch = u.v.cosh();
                    Dual {
                        v: u.v.tanh(),
                        d: u.d / (ch * ch),
                    }
                }
                FuncKind::Exp => {
                    let ev = u.v.exp();
                    Dual {
                        v: ev,
                        d: ev * u.d,
                    }
                }
                FuncKind::Ln | FuncKind::Log => {
                    if u.v <= 0.0 {
                        return DualEval::NonDiff;
                    }
                    Dual {
                        v: u.v.ln(),
                        d: u.d / u.v,
                    }
                }
                FuncKind::Log10 => {
                    if u.v <= 0.0 {
                        return DualEval::NonDiff;
                    }
                    Dual {
                        v: u.v.log10(),
                        d: u.d / (u.v * 10.0_f64.ln()),
                    }
                }
                FuncKind::Sqrt => {
                    if u.v <= 0.0 {
                        return DualEval::NonDiff;
                    }
                    let sv = u.v.sqrt();
                    Dual {
                        v: sv,
                        d: u.d / (2.0 * sv),
                    }
                }
                FuncKind::Abs => {
                    if u.v > 0.0 {
                        Dual { v: u.v, d: u.d }
                    } else if u.v < 0.0 {
                        Dual { v: -u.v, d: -u.d }
                    } else if u.d == 0.0 {
                        Dual { v: 0.0, d: 0.0 }
                    } else {
                        // Exact cusp nondifferentiability: MUST NOT fall back to central difference! (P1-14)
                        return DualEval::NonDiff;
                    }
                }
                FuncKind::Floor | FuncKind::Ceil | FuncKind::Sign => {
                    // Constant step functions independent of `diff_var` (e.g. `x + floor(pi)`) have derivative 0.
                    if !args[0].free_symbols().contains(diff_var) {
                        let cval = match kind {
                            FuncKind::Floor => u.v.floor(),
                            FuncKind::Ceil => u.v.ceil(),
                            FuncKind::Sign => {
                                if u.v > 0.0 {
                                    1.0
                                } else if u.v < 0.0 {
                                    -1.0
                                } else {
                                    0.0
                                }
                            }
                            _ => unreachable!(),
                        };
                        Dual { v: cval, d: 0.0 }
                    } else {
                        return DualEval::NonDiff;
                    }
                }
                _ => return DualEval::Unsupported,
            }
        }
        Expr::Func {
            kind: FuncKind::Log,
            args,
        } if args.len() == 2 => {
            let u = try_dual!(eval_dual_budgeted(&args[0], diff_var, env, d, max_depth, budget));
            let b = try_dual!(eval_dual_budgeted(&args[1], diff_var, env, d, max_depth, budget));
            if u.v <= 0.0 || b.v <= 0.0 || (b.v - 1.0).abs() < 1e-15 {
                return DualEval::NonDiff;
            }
            let lnu = Dual {
                v: u.v.ln(),
                d: u.d / u.v,
            };
            let lnb = Dual {
                v: b.v.ln(),
                d: b.d / b.v,
            };
            Dual {
                v: lnu.v / lnb.v,
                d: (lnu.d * lnb.v - lnu.v * lnb.d) / (lnb.v * lnb.v),
            }
        }
        _ => return DualEval::Unsupported,
    };
    if res.is_finite() {
        DualEval::Ok(res)
    } else {
        DualEval::NonDiff
    }
}

/// Evaluate `d^order / d(var)^order (body)` at `env`.
pub fn eval_derivative_real(
    body: &Expr,
    var: &str,
    order: u32,
    env: &HashMap<String, f64>,
    depth: usize,
    max_depth: usize,
) -> Option<f64> {
    let mut budget = EvalBudget::unlimited_steps(50_000);
    eval_derivative_real_budgeted(body, var, order, env, depth, max_depth, &mut budget)
}

pub fn eval_derivative_real_budgeted(
    body: &Expr,
    var: &str,
    order: u32,
    env: &HashMap<String, f64>,
    depth: usize,
    max_depth: usize,
    budget: &mut EvalBudget,
) -> Option<f64> {
    if depth > max_depth || !budget.tick() {
        return None;
    }
    if order == 0 {
        return eval_real_budgeted(body, env, depth, max_depth, budget);
    }
    if order == 1 {
        match eval_dual_budgeted(body, var, env, depth, max_depth, budget) {
            DualEval::Ok(dual) => return Some(dual.d),
            DualEval::NonDiff => return None,
            DualEval::Unsupported => {}
        }
        // Fallback for eligible unsupported ops (e.g. Sum/Integral/UndefinedFunc):
        // require left and right one-sided derivatives to agree so cusps never evaluate to 0!
        let x0 = *env.get(var)?;
        let h = 1e-4 * x0.abs().max(1.0);
        let mut e = env.clone();
        e.insert(var.to_string(), x0);
        let f0 = eval_real_budgeted(body, &e, depth + 1, max_depth, budget)?;
        e.insert(var.to_string(), x0 - 2.0 * h);
        let fm2 = eval_real_budgeted(body, &e, depth + 1, max_depth, budget)?;
        e.insert(var.to_string(), x0 - h);
        let fm1 = eval_real_budgeted(body, &e, depth + 1, max_depth, budget)?;
        e.insert(var.to_string(), x0 + h);
        let fp1 = eval_real_budgeted(body, &e, depth + 1, max_depth, budget)?;
        e.insert(var.to_string(), x0 + 2.0 * h);
        let fp2 = eval_real_budgeted(body, &e, depth + 1, max_depth, budget)?;
        let d_left = (3.0 * f0 - 4.0 * fm1 + fm2) / (2.0 * h);
        let d_right = (-3.0 * f0 + 4.0 * fp1 - fp2) / (2.0 * h);
        if !d_left.is_finite()
            || !d_right.is_finite()
            || (d_left - d_right).abs() > 1e-3 * d_left.abs().max(d_right.abs()).max(1.0)
        {
            return None;
        }
        let res = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
        return if res.is_finite() { Some(res) } else { None };
    }
    if order == 2 {
        // Require the 1st derivative to exist at the center point (rejects `d^2/dx^2 |x|` at `x=0`!)
        let _ = eval_derivative_real_budgeted(body, var, 1, env, depth + 1, max_depth, budget)?;
        let x0 = *env.get(var)?;
        let h = 1e-4 * x0.abs().clamp(1.0, 4.0);
        let mut e = env.clone();
        e.insert(var.to_string(), x0 - 2.0 * h);
        let dm2 = eval_derivative_real_budgeted(body, var, 1, &e, depth + 1, max_depth, budget)?;
        e.insert(var.to_string(), x0 - h);
        let dm1 = eval_derivative_real_budgeted(body, var, 1, &e, depth + 1, max_depth, budget)?;
        e.insert(var.to_string(), x0 + h);
        let dp1 = eval_derivative_real_budgeted(body, var, 1, &e, depth + 1, max_depth, budget)?;
        e.insert(var.to_string(), x0 + 2.0 * h);
        let dp2 = eval_derivative_real_budgeted(body, var, 1, &e, depth + 1, max_depth, budget)?;
        let res = (dm2 - 8.0 * dm1 + 8.0 * dp1 - dp2) / (12.0 * h);
        return if res.is_finite() { Some(res) } else { None };
    }
    if order <= 4 {
        let _ = eval_derivative_real_budgeted(body, var, order - 1, env, depth + 1, max_depth, budget)?;
        let x0 = *env.get(var)?;
        let h = 1e-3 * x0.abs().max(1.0);
        let mut e = env.clone();
        e.insert(var.to_string(), x0 + h);
        let dp = eval_derivative_real_budgeted(body, var, order - 1, &e, depth + 1, max_depth, budget)?;
        e.insert(var.to_string(), x0 - h);
        let dm = eval_derivative_real_budgeted(body, var, order - 1, &e, depth + 1, max_depth, budget)?;
        let res = (dp - dm) / (2.0 * h);
        return if res.is_finite() { Some(res) } else { None };
    }
    None
}

// 16-point Gauss-Legendre nodes and weights on [-1, 1]
const GL16_X: [f64; 16] = [
    -0.9894009349916499,
    -0.9445750230732326,
    -0.8656312023878318,
    -0.7554044083550030,
    -0.6178762444026438,
    -0.4580167776572274,
    -0.2816035507792589,
    -0.0950125098376374,
    0.0950125098376374,
    0.2816035507792589,
    0.4580167776572274,
    0.6178762444026438,
    0.7554044083550030,
    0.8656312023878318,
    0.9445750230732326,
    0.9894009349916499,
];

const GL16_W: [f64; 16] = [
    0.0271524594117541,
    0.0622535239386479,
    0.0951585116824928,
    0.1246289712555339,
    0.1495959888165767,
    0.1691565193950025,
    0.1826034150449236,
    0.1894506104550685,
    0.1894506104550685,
    0.1826034150449236,
    0.1691565193950025,
    0.1495959888165767,
    0.1246289712555339,
    0.0951585116824928,
    0.0622535239386479,
    0.0271524594117541,
];

fn composite_gl16<F: FnMut(f64) -> Option<f64>>(
    a: f64,
    b: f64,
    panels: usize,
    mut f: F,
) -> Option<f64> {
    let h = (b - a) / (panels as f64);
    let mut total = 0.0;
    for p in 0..panels {
        let lo = a + (p as f64) * h;
        let mid = lo + 0.5 * h;
        let half = 0.5 * h;
        let mut panel_sum = 0.0;
        for (&xi, &wi) in GL16_X.iter().zip(GL16_W.iter()) {
            let x = mid + half * xi;
            let y = f(x)?;
            if !y.is_finite() {
                return None;
            }
            panel_sum += wi * y;
        }
        total += half * panel_sum;
    }
    if total.is_finite() { Some(total) } else { None }
}

/// Evaluate definite integral via asymmetric two-level Gauss-Legendre quadrature with
/// convergence verification (rejects divergent improper integrals like `\int_{-1}^1 1/x dx`
/// and discontinuous step integrands like `floor`/`ceil`, fixes P1-12).
pub fn eval_definite_integral_real(
    body: &Expr,
    var: &str,
    lo_expr: &Expr,
    hi_expr: &Expr,
    env: &HashMap<String, f64>,
    depth: usize,
    max_depth: usize,
) -> Option<f64> {
    let mut budget = EvalBudget::unlimited_steps(50_000);
    eval_definite_integral_real_budgeted(body, var, lo_expr, hi_expr, env, depth, max_depth, &mut budget)
}

pub fn eval_definite_integral_real_budgeted(
    body: &Expr,
    var: &str,
    lo_expr: &Expr,
    hi_expr: &Expr,
    env: &HashMap<String, f64>,
    depth: usize,
    max_depth: usize,
    budget: &mut EvalBudget,
) -> Option<f64> {
    if depth > max_depth || !budget.tick() {
        return None;
    }
    if body.contains_discontinuous_step_of(var) {
        return None;
    }
    let lo = eval_real_budgeted(lo_expr, env, depth, max_depth, budget)?;
    let hi = eval_real_budgeted(hi_expr, env, depth, max_depth, budget)?;
    if lo == hi {
        // Guard against exact bounds collapsing in f64 (e.g. `[2^53, 2^53 + 1]`):
        // if both bounds are exact rationals and differ, do NOT return 0!
        if lo_expr.free_symbols().is_empty() && hi_expr.free_symbols().is_empty() {
            let bcfg = BudgetConfig::default();
            if let (Some(r_lo), Some(r_hi)) = (
                eval_exact_rational(lo_expr, &bcfg, 0),
                eval_exact_rational(hi_expr, &bcfg, 0),
            ) {
                if r_lo != r_hi {
                    return None;
                }
            }
        }
        return Some(0.0);
    }
    let (a, b, sign) = if lo <= hi {
        (lo, hi, 1.0)
    } else {
        (hi, lo, -1.0)
    };
    let mut local = env.clone();

    let val = if a.is_finite() && b.is_finite() {
        // Asymmetric split destroys symmetric principal-value cancellation on `\int_{-1}^1 1/x dx`!
        let m = a + 0.371913 * (b - a);
        let i_coarse = composite_gl16(a, m, 2, |x| {
            local.insert(var.to_string(), x);
            eval_real_budgeted(body, &local, depth + 1, max_depth, budget)
        })? + composite_gl16(m, b, 3, |x| {
            local.insert(var.to_string(), x);
            eval_real_budgeted(body, &local, depth + 1, max_depth, budget)
        })?;
        let m2 = a + 0.618034 * (b - a);
        let i_fine = composite_gl16(a, m2, 4, |x| {
            local.insert(var.to_string(), x);
            eval_real_budgeted(body, &local, depth + 1, max_depth, budget)
        })? + composite_gl16(m2, b, 5, |x| {
            local.insert(var.to_string(), x);
            eval_real_budgeted(body, &local, depth + 1, max_depth, budget)
        })?;
        if (i_fine - i_coarse).abs() > 1e-5 * i_fine.abs().max(1.0) {
            return None;
        }
        i_fine
    } else if a.is_finite() && b == f64::INFINITY {
        let mut eval_semi = |t: f64| -> Option<f64> {
            let omt = 1.0 - t;
            let x = a + t / omt;
            local.insert(var.to_string(), x);
            let y = eval_real_budgeted(body, &local, depth + 1, max_depth, budget)?;
            Some(y / (omt * omt))
        };
        let i_coarse = composite_gl16(0.0, 1.0, 5, &mut eval_semi)?;
        let i_fine = composite_gl16(0.0, 1.0, 8, &mut eval_semi)?;
        if (i_fine - i_coarse).abs() > 1e-5 * i_fine.abs().max(1.0) {
            return None;
        }
        i_fine
    } else if a == f64::NEG_INFINITY && b.is_finite() {
        let mut eval_semi = |t: f64| -> Option<f64> {
            let omt = 1.0 - t;
            let x = b - t / omt;
            local.insert(var.to_string(), x);
            let y = eval_real_budgeted(body, &local, depth + 1, max_depth, budget)?;
            Some(y / (omt * omt))
        };
        let i_coarse = composite_gl16(0.0, 1.0, 5, &mut eval_semi)?;
        let i_fine = composite_gl16(0.0, 1.0, 8, &mut eval_semi)?;
        if (i_fine - i_coarse).abs() > 1e-5 * i_fine.abs().max(1.0) {
            return None;
        }
        i_fine
    } else if a == f64::NEG_INFINITY && b == f64::INFINITY {
        // By definition, `\int_{-oo}^{oo} f(x) dx` converges iff BOTH `\int_{-oo}^0` and `\int_0^{oo}` converge separately!
        let eval_pos_half = |panels: usize, local: &mut HashMap<String, f64>, budget: &mut EvalBudget| -> Option<f64> {
            composite_gl16(0.0, 1.0, panels, |t| {
                let omt = 1.0 - t;
                let x = t / omt;
                local.insert(var.to_string(), x);
                let y = eval_real_budgeted(body, local, depth + 1, max_depth, budget)?;
                Some(y / (omt * omt))
            })
        };
        let eval_neg_half = |panels: usize, local: &mut HashMap<String, f64>, budget: &mut EvalBudget| -> Option<f64> {
            composite_gl16(0.0, 1.0, panels, |t| {
                let omt = 1.0 - t;
                let x = -t / omt;
                local.insert(var.to_string(), x);
                let y = eval_real_budgeted(body, local, depth + 1, max_depth, budget)?;
                Some(y / (omt * omt))
            })
        };
        let pos_c = eval_pos_half(5, &mut local, budget)?;
        let pos_f = eval_pos_half(8, &mut local, budget)?;
        if (pos_f - pos_c).abs() > 1e-5 * pos_f.abs().max(1.0) {
            return None;
        }
        let neg_c = eval_neg_half(5, &mut local, budget)?;
        let neg_f = eval_neg_half(8, &mut local, budget)?;
        if (neg_f - neg_c).abs() > 1e-5 * neg_f.abs().max(1.0) {
            return None;
        }
        pos_f + neg_f
    } else {
        return None;
    };

    Some(sign * val)
}

/// Evaluate `\lim_{var -> point} body` via two independent incommensurate approach sequences
/// + Aitken acceleration, requiring both sides to agree for two-sided limits (fixes P1-13).
pub fn eval_limit_real(
    body: &Expr,
    var: &str,
    point_expr: &Expr,
    dir: LimitDir,
    env: &HashMap<String, f64>,
    depth: usize,
    max_depth: usize,
) -> Option<f64> {
    let mut budget = EvalBudget::unlimited_steps(50_000);
    eval_limit_real_budgeted(body, var, point_expr, dir, env, depth, max_depth, &mut budget)
}

pub fn eval_limit_real_budgeted(
    body: &Expr,
    var: &str,
    point_expr: &Expr,
    dir: LimitDir,
    env: &HashMap<String, f64>,
    depth: usize,
    max_depth: usize,
    budget: &mut EvalBudget,
) -> Option<f64> {
    if depth > max_depth || !budget.tick() {
        return None;
    }
    let pt = eval_real_budgeted(point_expr, env, depth, max_depth, budget)?;
    let mut local = env.clone();

    let eval_at = |local: &mut HashMap<String, f64>, x: f64, budget: &mut EvalBudget| -> Option<f64> {
        local.insert(var.to_string(), x);
        eval_real_budgeted(body, local, depth + 1, max_depth, budget)
    };

    if pt.is_infinite() {
        let sgn = if pt.is_sign_positive() { 1.0 } else { -1.0 };
        let run_inf_seq = |base: f64, ratio: f64, local: &mut HashMap<String, f64>, budget: &mut EvalBudget| -> Option<f64> {
            let mut vals = Vec::with_capacity(9);
            let mut x = base;
            let mut invalid_tail = 0usize;
            for _ in 0..9 {
                match eval_at(local, sgn * x, budget) {
                    Some(v) if v.is_finite() => {
                        vals.push(v);
                        invalid_tail = 0;
                    }
                    _ => {
                        invalid_tail += 1;
                    }
                }
                x *= ratio;
                if !x.is_finite() || x > 5e6 {
                    break;
                }
            }
            // Reject if budget genuinely exhausted (failed tick) or farthest samples are undefined
            if budget.is_exhausted() || invalid_tail >= 2 {
                return None;
            }
            extrapolate_sequence(&vals)
        };
        let a = run_inf_seq(13.7, 3.713, &mut local, budget)?;
        let b = run_inf_seq(19.3, 4.197, &mut local, budget)?;
        if budget.is_exhausted() {
            return None;
        }
        return agree_limits(a, b, 1e-4);
    }

    let one_sided = |local: &mut HashMap<String, f64>, side: f64, budget: &mut EvalBudget| -> Option<f64> {
        let run_seq = |start: f64, ratio: f64, local: &mut HashMap<String, f64>, budget: &mut EvalBudget| -> Option<f64> {
            // Stay in [~3e-6, ~0.1] * scale to avoid catastrophic cancellation in `(1-cos(h))/h^2`
            // while still reaching `> 1e5` for `1/x` as `x -> 0+`, and reject collapsed steps or invalid tails!
            let base_scale = pt.abs().max(1.0);
            let mut vals = Vec::with_capacity(9);
            let mut h = start * base_scale;
            let mut prev_x: Option<f64> = None;
            let mut invalid_tail = 0usize;
            for _ in 0..9 {
                let x = pt + side * h;
                if x == pt || (x - pt).signum() != side.signum() {
                    break;
                }
                if let Some(px) = prev_x {
                    if (x - pt).abs() >= (px - pt).abs() {
                        break;
                    }
                }
                prev_x = Some(x);
                match eval_at(local, x, budget) {
                    Some(v) if v.is_finite() => {
                        vals.push(v);
                        invalid_tail = 0;
                    }
                    _ => {
                        invalid_tail += 1;
                    }
                }
                h *= ratio;
            }
            // Reject if budget genuinely exhausted or closest samples to `pt` are undefined
            if budget.is_exhausted() || invalid_tail >= 2 {
                return None;
            }
            extrapolate_sequence(&vals)
        };
        // Two incommensurate ratios prevent aliasing oscillatory limits like `cos(2*pi/x)`!
        let a = run_seq(0.1171, 0.2737, local, budget)?;
        let b = run_seq(0.0813, 0.3119, local, budget)?;
        let agreed = agree_limits(a, b, 1e-4)?;
        // Never classify a function with a finite value at `pt` (e.g. `1/(x^2 + 10^{-20})` at `x=0`) as +/-infinity,
        // and NEVER fail open if `eval_at` returned `None` due to budget exhaustion (P0-30)!
        if agreed.is_infinite() {
            let at_pt = eval_at(local, pt, budget);
            if budget.is_exhausted() {
                return None;
            }
            if let Some(v) = at_pt {
                if v.is_finite() {
                    return None;
                }
            }
        }
        Some(agreed)
    };

    match dir {
        LimitDir::Plus => one_sided(&mut local, 1.0, budget),
        LimitDir::Minus => one_sided(&mut local, -1.0, budget),
        LimitDir::Both => {
            // For two-sided limits, BOTH left and right MUST exist and agree tightly
            // (tight 1e-7 relative tolerance rejects jump discontinuities like `100000 + sign(x)`!)
            let r = one_sided(&mut local, 1.0, budget)?;
            let l = one_sided(&mut local, -1.0, budget)?;
            agree_limits(l, r, 1e-7)
        }
    }
}

fn agree_limits(a: f64, b: f64, rel_tol: f64) -> Option<f64> {
    if a.is_infinite() && b.is_infinite() {
        return if a.signum() == b.signum() {
            Some(a)
        } else {
            None
        };
    }
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    if a == b {
        return Some(a);
    }
    // Use scale-relative tolerance (never average opposite-sign +/-1e-5 into 0!) and overflow-safe mean!
    let mag = a.abs().max(b.abs());
    let tol = (rel_tol * mag).max(1e-9);
    if (a - b).abs() <= tol {
        let mid = a + 0.5 * (b - a);
        if mid.is_finite() { Some(mid) } else { None }
    } else {
        None
    }
}

fn extrapolate_sequence(vals: &[f64]) -> Option<f64> {
    if vals.len() < 4 {
        return None;
    }
    let n = vals.len();
    let v0 = vals[n - 4];
    let v1 = vals[n - 3];
    let v2 = vals[n - 2];
    let v3 = vals[n - 1];

    // Check monotonic divergence to +/- infinity (handles `\lim_{x->0^+} 1/x = +\infty`, P1-13)
    if v3.abs() > 1e5
        && v2.abs() > 1e4
        && v1.abs() > 1e3
        && v3.signum() == v2.signum()
        && v2.signum() == v1.signum()
        && v3.abs() > 2.5 * v2.abs()
        && v2.abs() > 2.5 * v1.abs()
    {
        return Some(if v3 > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        });
    }

    let d0 = (v1 - v0).abs();
    let d1 = (v2 - v1).abs();
    let d2 = (v3 - v2).abs();
    let scale = v3.abs().max(1.0);

    // Require genuine monotonic-ish contraction across 3 differences (rejects oscillatory sequences!),
    // with a tight plateau tolerance (1e-5 * scale) when all 4 terminal samples have already stabilized.
    let stabilized = d0 <= 1e-4 * scale && d1 <= 1e-5 * scale && d2 <= 1e-5 * scale;
    if stabilized || (d2 <= 1e-3 * scale && d2 <= d1 * 1.05 + 1e-12 && d1 <= d0 * 1.1 + 1e-12) {
        let denom = v3 - 2.0 * v2 + v1;
        if denom.abs() > 1e-14 {
            let aitken = v3 - (v3 - v2) * (v3 - v2) / denom;
            if aitken.is_finite() && (aitken - v3).abs() <= 10.0 * d2 + 1e-8 {
                return Some(aitken);
            }
        }
        return Some(v3);
    }

    // Slow but strictly geometric contraction (e.g. `1/sqrt(x)` or `x^{-1/4}` as `x -> +oo`):
    // validate with two successive Aitken estimates agreeing tightly.
    if d0 > 1e-12 && d1 > 1e-12 && d2 > 1e-12 && d2 < 0.92 * d1 && d1 < 0.92 * d0 {
        let r1 = d1 / d0;
        let r2 = d2 / d1;
        if (r2 - r1).abs() <= 0.15 {
            let denom1 = v2 - 2.0 * v1 + v0;
            let denom2 = v3 - 2.0 * v2 + v1;
            if denom1.abs() > 1e-14 && denom2.abs() > 1e-14 {
                let a1 = v2 - (v2 - v1) * (v2 - v1) / denom1;
                let a2 = v3 - (v3 - v2) * (v3 - v2) / denom2;
                if a1.is_finite()
                    && a2.is_finite()
                    && (a2 - a1).abs() <= 1e-3 * a2.abs().max(1.0)
                {
                    return Some(a2);
                }
            }
        }
    }
    None
}

/// Checked binary exponentiation for `BigInt` enforcing exact bit-length bounds at every step.
fn pow_bigint_bounded(mut base: BigInt, mut exp: u32, max_bits: u64) -> Option<BigInt> {
    if exp == 0 {
        return Some(BigInt::from(1));
    }
    if base.is_zero() {
        return Some(BigInt::from(0));
    }
    let abs_bits = base.bits();
    // Exact lower bound on bit-length of |base|^exp: `(abs_bits - 1) * exp + 1` for |base| >= 2
    if abs_bits >= 2 && (abs_bits - 1).saturating_mul(exp as u64) >= max_bits {
        return None;
    }
    let mut acc = BigInt::from(1);
    loop {
        if (exp & 1) == 1 {
            acc *= &base;
            if acc.bits() > max_bits {
                return None;
            }
        }
        exp >>= 1;
        if exp == 0 {
            break;
        }
        base = &base * &base;
        if base.bits() > max_bits {
            return None;
        }
    }
    Some(acc)
}

/// Round an exact `BigRational` to `places` decimal places as an exact `BigInt` scaled by `10^places`.
pub fn round_rational_to_places(r: &BigRational, places: i32) -> Option<BigInt> {
    if !(-100..=100).contains(&places) {
        return None;
    }
    let scaled = if places >= 0 {
        r * BigRational::from_integer(BigInt::from(10u32).pow(places as u32))
    } else {
        r / BigRational::from_integer(BigInt::from(10u32).pow((-places) as u32))
    };
    let numer = scaled.numer();
    let denom = scaled.denom();
    let q = numer / denom;
    let rem = numer % denom;
    let twice_rem = rem.abs() * 2;
    if &twice_rem >= denom {
        if numer.is_negative() {
            Some(q - 1)
        } else {
            Some(q + 1)
        }
    } else {
        Some(q)
    }
}

/// Round a `f64` to `places` decimal places and compare equality (matching `sympy.Float.round(places)`).
pub fn float_rounded_eq(a: f64, b: f64, places: i32) -> bool {
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let scale = 10_f64.powi(places);
    if !scale.is_finite() || scale == 0.0 {
        return a == b;
    }
    let mag = a.abs().max(b.abs());
    // When magnitude * scale exceeds f64's exact precision, never introduce a loose relative tolerance
    // that conflates distinguishable integers like `1e16` vs `1e16 + 2`!
    if mag * scale > 1e14 {
        let half_step = 0.5 / scale;
        if mag > 1e15 && half_step < 1.0 {
            return a == b;
        }
        return (a - b).abs() < half_step;
    }
    let ra = (a * scale).round();
    let rb = (b * scale).round();
    ra == rb
}
