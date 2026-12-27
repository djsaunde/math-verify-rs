//! Bounded algebraic simplifier, matrix arithmetic evaluator, and relation-to-set solver.

use crate::ast::{Expr, FuncKind, MathConst, RelOp};
use crate::config::BudgetConfig;
use crate::numeric::{eval_exact_rational, eval_real, eval_real_const};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use std::collections::HashMap;

/// Perform bounded bottom-up simplification:
/// - Fold exact rational arithmetic (within bit budget)
/// - Detect division by exact 0 -> `ComplexInfinity` (`zoo`, matching SymPy for `12:00`)
/// - Evaluate matrix addition, scalar multiplication, and matrix multiplication
/// - Flatten & canonically sort commutative `Add` / `Mul`
pub fn simplify_basic(expr: Expr, budget: &BudgetConfig) -> Expr {
    let mut steps = 0usize;
    simplify_inner(expr, budget, 0, &mut steps)
}

fn simplify_inner(expr: Expr, budget: &BudgetConfig, depth: usize, steps: &mut usize) -> Expr {
    if depth > budget.max_depth || *steps > budget.max_rewrite_steps {
        return expr;
    }
    *steps += 1;
    let d = depth + 1;

    match expr {
        Expr::Neg(a) => {
            let a = simplify_inner(*a, budget, d, steps);
            match a {
                Expr::Int(n) => Expr::Int(-n),
                Expr::Rational(r) => Expr::Rational(-r),
                Expr::Float(f, s) => {
                    let ns = if let Some(rest) = s.strip_prefix('-') {
                        rest.to_string()
                    } else {
                        format!("-{}", s)
                    };
                    Expr::Float(-f, ns)
                }
                Expr::Const(MathConst::Infinity) => Expr::Const(MathConst::NegInfinity),
                Expr::Const(MathConst::NegInfinity) => Expr::Const(MathConst::Infinity),
                Expr::Neg(inner) => *inner,
                Expr::Matrix { rows, cols, data } => Expr::Matrix {
                    rows,
                    cols,
                    data: data
                        .into_iter()
                        .map(|x| simplify_inner(Expr::Neg(Box::new(x)), budget, d, steps))
                        .collect(),
                },
                other => Expr::Neg(Box::new(other)),
            }
        }

        Expr::Percent(a) => {
            let a = simplify_inner(*a, budget, d, steps);
            Expr::Percent(Box::new(a))
        }

        Expr::Add(terms) => {
            let mut flat = Vec::with_capacity(terms.len());
            for t in terms {
                let s = simplify_inner(t, budget, d, steps);
                match s {
                    Expr::Add(inner) => flat.extend(inner),
                    other => flat.push(other),
                }
            }

            // Matrix addition if all terms are same-shape matrices
            if flat.len() >= 2 && flat.iter().all(|e| matches!(e, Expr::Matrix { .. })) {
                if let Some(m) = add_matrices(&flat, budget, d, steps) {
                    return m;
                }
            }

            // Fold exact rational constants
            let mut const_sum = BigRational::zero();
            let mut has_const = false;
            let mut rest = Vec::new();
            for item in flat {
                match item {
                    Expr::Int(n) => {
                        const_sum += BigRational::from_integer(n);
                        has_const = true;
                    }
                    Expr::Rational(r) => {
                        const_sum += r;
                        has_const = true;
                    }
                    other => rest.push(other),
                }
            }

            if has_const && (!const_sum.is_zero() || rest.is_empty()) {
                rest.push(rational_to_expr(const_sum));
            }
            if rest.is_empty() {
                return Expr::zero();
            }
            if rest.len() == 1 {
                return rest.into_iter().next().unwrap();
            }
            rest.sort_by_key(|e| e.to_string());
            Expr::Add(rest)
        }

        Expr::Mul(factors) => {
            let mut flat = Vec::with_capacity(factors.len());
            for f in factors {
                let s = simplify_inner(f, budget, d, steps);
                match s {
                    Expr::Mul(inner) => flat.extend(inner),
                    other => flat.push(other),
                }
            }

            // Preserve matrix multiplication order (non-commutative!)
            if flat.iter().any(|e| matches!(e, Expr::Matrix { .. })) {
                if let Some(m) = mul_with_matrices(&flat, budget, d, steps) {
                    return m;
                }
                return Expr::Mul(flat);
            }

            // Fold exact rational constants (careful: do NOT swallow Percent marker!)
            let mut const_prod = BigRational::one();
            let mut has_const = false;
            let mut rest = Vec::new();
            for item in flat {
                match item {
                    Expr::Int(n) => {
                        if n.is_zero() {
                            return Expr::zero();
                        }
                        const_prod *= BigRational::from_integer(n);
                        has_const = true;
                    }
                    Expr::Rational(r) => {
                        if r.is_zero() {
                            return Expr::zero();
                        }
                        const_prod *= r;
                        has_const = true;
                    }
                    Expr::Neg(inner) => {
                        const_prod = -const_prod;
                        has_const = true;
                        rest.push(*inner);
                    }
                    other => rest.push(other),
                }
            }

            if rest.is_empty() {
                return rational_to_expr(const_prod);
            }
            if has_const && const_prod == -BigRational::one() && rest.len() == 1 {
                return Expr::Neg(Box::new(rest.into_iter().next().unwrap()));
            }
            rest.sort_by_key(|e| e.to_string());
            if has_const && !const_prod.is_one() {
                rest.insert(0, rational_to_expr(const_prod));
            }
            if rest.len() == 1 {
                return rest.into_iter().next().unwrap();
            }
            Expr::Mul(rest)
        }

        Expr::Div(a, b) => {
            let a = simplify_inner(*a, budget, d, steps);
            let b = simplify_inner(*b, budget, d, steps);
            if b.is_zero() {
                return Expr::Const(MathConst::ComplexInfinity);
            }
            if let (Some(ra), Some(rb)) = (
                eval_exact_rational(&a, budget, d),
                eval_exact_rational(&b, budget, d),
            ) {
                if !rb.is_zero() {
                    let q = ra / rb;
                    if q.numer().bits() <= budget.max_bigint_bits
                        && q.denom().bits() <= budget.max_bigint_bits
                    {
                        return rational_to_expr(q);
                    }
                }
            }
            Expr::Div(Box::new(a), Box::new(b))
        }

        Expr::Pow(a, b) => {
            let a = simplify_inner(*a, budget, d, steps);
            let b = simplify_inner(*b, budget, d, steps);
            if let Expr::Int(ref e) = b {
                if e.is_one() {
                    return a;
                }
                if e.is_zero() && !a.is_zero() {
                    return Expr::one();
                }
            }
            if let Expr::Matrix { rows, cols, data } = &a {
                if *rows == *cols {
                    if let Expr::Int(ref e) = b {
                        if *e == BigInt::from(-1) {
                            if let Some(inv) = invert_matrix_exact(*rows, data, budget) {
                                return inv;
                            }
                        } else if let Some(k) = e.to_u32() {
                            if k <= 16 {
                                if let Some(pk) = power_matrix(*rows, data, k, budget, d, steps) {
                                    return pk;
                                }
                            }
                        }
                    }
                }
            }
            if let Some(r) = eval_exact_rational(&Expr::Pow(Box::new(a.clone()), Box::new(b.clone())), budget, d) {
                return rational_to_expr(r);
            }
            Expr::Pow(Box::new(a), Box::new(b))
        }

        Expr::Transpose(m) => {
            let m = simplify_inner(*m, budget, d, steps);
            if let Expr::Matrix { rows, cols, data } = m {
                let mut tdata = Vec::with_capacity(rows * cols);
                for c in 0..cols {
                    for r in 0..rows {
                        tdata.push(data[r * cols + c].clone());
                    }
                }
                Expr::Matrix {
                    rows: cols,
                    cols: rows,
                    data: tdata,
                }
            } else {
                Expr::Transpose(Box::new(m))
            }
        }

        Expr::Func { kind, args } => {
            let args: Vec<Expr> = args
                .into_iter()
                .map(|a| simplify_inner(a, budget, d, steps))
                .collect();
            if kind == FuncKind::Abs && args.len() == 1 {
                if let Some(r) = eval_exact_rational(&args[0], budget, d) {
                    return rational_to_expr(if r < BigRational::zero() { -r } else { r });
                }
            }
            if kind == FuncKind::Det && args.len() == 1 {
                if let Expr::Matrix { rows, cols, data } = &args[0] {
                    if *rows == *cols {
                        if let Some(det) = det_matrix(*rows, data, budget, d, steps) {
                            return det;
                        }
                    }
                }
            }
            if kind == FuncKind::Trace && args.len() == 1 {
                if let Expr::Matrix { rows, cols, data } = &args[0] {
                    if *rows == *cols {
                        let diag: Vec<Expr> = (0..*rows).map(|i| data[i * (*cols) + i].clone()).collect();
                        return simplify_inner(Expr::Add(diag), budget, d, steps);
                    }
                }
            }
            if kind == FuncKind::Rank && args.len() == 1 {
                if let Expr::Matrix { rows, cols, data } = &args[0] {
                    if let Some(rk) = rank_matrix_exact(*rows, *cols, data, budget) {
                        return Expr::int(rk as i64);
                    }
                }
            }
            Expr::Func { kind, args }
        }

        Expr::Matrix { rows, cols, data } => Expr::Matrix {
            rows,
            cols,
            data: data
                .into_iter()
                .map(|x| simplify_inner(x, budget, d, steps))
                .collect(),
        },

        Expr::Tuple(v) => Expr::Tuple(
            v.into_iter()
                .map(|x| simplify_inner(x, budget, d, steps))
                .collect(),
        ),

        Expr::FiniteSet(v) => Expr::FiniteSet(
            v.into_iter()
                .map(|x| simplify_inner(x, budget, d, steps))
                .collect(),
        ),

        Expr::Interval {
            start,
            end,
            left_open,
            right_open,
        } => Expr::Interval {
            start: Box::new(simplify_inner(*start, budget, d, steps)),
            end: Box::new(simplify_inner(*end, budget, d, steps)),
            left_open,
            right_open,
        },

        Expr::Union(v) => Expr::Union(
            v.into_iter()
                .map(|x| simplify_inner(x, budget, d, steps))
                .collect(),
        ),

        Expr::Intersection(v) => Expr::Intersection(
            v.into_iter()
                .map(|x| simplify_inner(x, budget, d, steps))
                .collect(),
        ),

        Expr::SetDiff(a, b) => Expr::SetDiff(
            Box::new(simplify_inner(*a, budget, d, steps)),
            Box::new(simplify_inner(*b, budget, d, steps)),
        ),

        Expr::Relation { op, lhs, rhs } => Expr::Relation {
            op,
            lhs: Box::new(simplify_inner(*lhs, budget, d, steps)),
            rhs: Box::new(simplify_inner(*rhs, budget, d, steps)),
        },

        Expr::And(v) => Expr::And(
            v.into_iter()
                .map(|x| simplify_inner(x, budget, d, steps))
                .collect(),
        ),

        Expr::Sum {
            var,
            lower,
            upper,
            body,
        } => Expr::Sum {
            var,
            lower: Box::new(simplify_inner(*lower, budget, d, steps)),
            upper: Box::new(simplify_inner(*upper, budget, d, steps)),
            body: Box::new(simplify_inner(*body, budget, d, steps)),
        },

        Expr::Prod {
            var,
            lower,
            upper,
            body,
        } => Expr::Prod {
            var,
            lower: Box::new(simplify_inner(*lower, budget, d, steps)),
            upper: Box::new(simplify_inner(*upper, budget, d, steps)),
            body: Box::new(simplify_inner(*body, budget, d, steps)),
        },

        Expr::Derivative { var, order, body } => Expr::Derivative {
            var,
            order,
            body: Box::new(simplify_inner(*body, budget, d, steps)),
        },

        Expr::Integral {
            var,
            lower,
            upper,
            body,
        } => Expr::Integral {
            var,
            lower: lower.map(|l| Box::new(simplify_inner(*l, budget, d, steps))),
            upper: upper.map(|u| Box::new(simplify_inner(*u, budget, d, steps))),
            body: Box::new(simplify_inner(*body, budget, d, steps)),
        },

        Expr::Limit {
            var,
            point,
            dir,
            body,
        } => Expr::Limit {
            var,
            point: Box::new(simplify_inner(*point, budget, d, steps)),
            dir,
            body: Box::new(simplify_inner(*body, budget, d, steps)),
        },

        Expr::Piecewise(branches) => Expr::Piecewise(
            branches
                .into_iter()
                .map(|(v, c)| {
                    (
                        simplify_inner(v, budget, d, steps),
                        c.map(|x| simplify_inner(x, budget, d, steps)),
                    )
                })
                .collect(),
        ),

        other => other,
    }
}

pub fn rational_to_expr(r: BigRational) -> Expr {
    if r.denom() == &BigInt::from(1) {
        Expr::Int(r.numer().clone())
    } else {
        Expr::Rational(r)
    }
}

fn add_matrices(
    terms: &[Expr],
    budget: &BudgetConfig,
    d: usize,
    steps: &mut usize,
) -> Option<Expr> {
    let (rows, cols) = match &terms[0] {
        Expr::Matrix { rows, cols, .. } => (*rows, *cols),
        _ => return None,
    };
    let mut acc: Vec<Expr> = match &terms[0] {
        Expr::Matrix { data, .. } => data.clone(),
        _ => return None,
    };
    for term in &terms[1..] {
        match term {
            Expr::Matrix {
                rows: r,
                cols: c,
                data,
            } if *r == rows && *c == cols => {
                for (a, b) in acc.iter_mut().zip(data.iter()) {
                    *a = simplify_inner(Expr::Add(vec![a.clone(), b.clone()]), budget, d, steps);
                }
            }
            _ => return None,
        }
    }
    Some(Expr::Matrix {
        rows,
        cols,
        data: acc,
    })
}

fn mul_with_matrices(
    factors: &[Expr],
    budget: &BudgetConfig,
    d: usize,
    steps: &mut usize,
) -> Option<Expr> {
    let mut acc = factors[0].clone();
    for f in &factors[1..] {
        acc = match (acc, f.clone()) {
            (
                Expr::Matrix {
                    rows: r1,
                    cols: c1,
                    data: d1,
                },
                Expr::Matrix {
                    rows: r2,
                    cols: c2,
                    data: d2,
                },
            ) => {
                if c1 != r2 || r1 * c2 > 256 {
                    return None;
                }
                let mut out = Vec::with_capacity(r1 * c2);
                for i in 0..r1 {
                    for j in 0..c2 {
                        let mut sum_terms = Vec::with_capacity(c1);
                        for k in 0..c1 {
                            sum_terms.push(Expr::Mul(vec![
                                d1[i * c1 + k].clone(),
                                d2[k * c2 + j].clone(),
                            ]));
                        }
                        out.push(simplify_inner(Expr::Add(sum_terms), budget, d, steps));
                    }
                }
                Expr::Matrix {
                    rows: r1,
                    cols: c2,
                    data: out,
                }
            }
            (
                scalar,
                Expr::Matrix {
                    rows,
                    cols,
                    data,
                },
            )
            | (
                Expr::Matrix {
                    rows,
                    cols,
                    data,
                },
                scalar,
            ) => Expr::Matrix {
                rows,
                cols,
                data: data
                    .into_iter()
                    .map(|x| simplify_inner(Expr::Mul(vec![scalar.clone(), x]), budget, d, steps))
                    .collect(),
            },
            (a, b) => Expr::Mul(vec![a, b]),
        };
    }
    Some(acc)
}

/// Exact/symbolic determinant for n x n matrices (exact Gaussian elimination for rational matrices;
/// cofactor expansion for small symbolic matrices up to 4x4).
fn det_matrix(
    n: usize,
    data: &[Expr],
    budget: &BudgetConfig,
    d: usize,
    steps: &mut usize,
) -> Option<Expr> {
    if n == 0 || n > 12 {
        return None;
    }
    if n == 1 {
        return Some(data[0].clone());
    }
    // Fast exact rational Gaussian elimination
    if let Some(rats) = data
        .iter()
        .map(|e| eval_exact_rational(e, budget, d))
        .collect::<Option<Vec<BigRational>>>()
    {
        let mut m = rats;
        let mut det = BigRational::one();
        for col in 0..n {
            let pivot_row = (col..n).find(|&r| !m[r * n + col].is_zero());
            let Some(pr) = pivot_row else {
                return Some(Expr::zero());
            };
            if pr != col {
                for k in col..n {
                    m.swap(col * n + k, pr * n + k);
                }
                det = -det;
            }
            let piv = m[col * n + col].clone();
            det *= &piv;
            if det.numer().bits() > budget.max_bigint_bits
                || det.denom().bits() > budget.max_bigint_bits
            {
                return None;
            }
            for r in (col + 1)..n {
                let factor = m[r * n + col].clone() / &piv;
                if factor.is_zero() {
                    continue;
                }
                for k in (col + 1)..n {
                    let sub = &factor * &m[col * n + k];
                    m[r * n + k] -= sub;
                }
            }
        }
        return Some(rational_to_expr(det));
    }

    // Symbolic 2x2 and 3x3 cofactor expansion
    if n == 2 {
        let expr = Expr::Add(vec![
            Expr::Mul(vec![data[0].clone(), data[3].clone()]),
            Expr::Neg(Box::new(Expr::Mul(vec![data[1].clone(), data[2].clone()]))),
        ]);
        return Some(simplify_inner(expr, budget, d, steps));
    }
    if n == 3 {
        let mut terms = Vec::with_capacity(3);
        for c in 0..3 {
            let mut minor = Vec::with_capacity(4);
            for r in 1..3 {
                for k in 0..3 {
                    if k != c {
                        minor.push(data[r * 3 + k].clone());
                    }
                }
            }
            let mdet = det_matrix(2, &minor, budget, d + 1, steps)?;
            let term = Expr::Mul(vec![data[c].clone(), mdet]);
            terms.push(if c % 2 == 1 { Expr::Neg(Box::new(term)) } else { term });
        }
        return Some(simplify_inner(Expr::Add(terms), budget, d, steps));
    }
    None
}

/// Exact Gauss-Jordan inverse for square rational matrices up to 10x10.
fn invert_matrix_exact(n: usize, data: &[Expr], budget: &BudgetConfig) -> Option<Expr> {
    if n == 0 || n > 10 {
        return None;
    }
    let rats: Vec<BigRational> = data
        .iter()
        .map(|e| eval_exact_rational(e, budget, 0))
        .collect::<Option<Vec<_>>>()?;

    let mut aug = vec![BigRational::zero(); n * 2 * n];
    for r in 0..n {
        for c in 0..n {
            aug[r * (2 * n) + c] = rats[r * n + c].clone();
        }
        aug[r * (2 * n) + n + r] = BigRational::one();
    }

    for col in 0..n {
        let pr = (col..n).find(|&r| !aug[r * (2 * n) + col].is_zero())?;
        if pr != col {
            for k in 0..(2 * n) {
                aug.swap(col * (2 * n) + k, pr * (2 * n) + k);
            }
        }
        let piv = aug[col * (2 * n) + col].clone();
        for k in 0..(2 * n) {
            aug[col * (2 * n) + k] /= &piv;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r * (2 * n) + col].clone();
            if factor.is_zero() {
                continue;
            }
            for k in 0..(2 * n) {
                let sub = &factor * &aug[col * (2 * n) + k];
                aug[r * (2 * n) + k] -= sub;
                if aug[r * (2 * n) + k].numer().bits() > budget.max_bigint_bits {
                    return None;
                }
            }
        }
    }

    let mut inv_data = Vec::with_capacity(n * n);
    for r in 0..n {
        for c in 0..n {
            inv_data.push(rational_to_expr(aug[r * (2 * n) + n + c].clone()));
        }
    }
    Some(Expr::Matrix {
        rows: n,
        cols: n,
        data: inv_data,
    })
}

/// Exact rank via row reduction for rational matrices up to 12x12.
fn rank_matrix_exact(rows: usize, cols: usize, data: &[Expr], budget: &BudgetConfig) -> Option<usize> {
    if rows == 0 || cols == 0 || rows > 12 || cols > 12 {
        return None;
    }
    let mut m: Vec<BigRational> = data
        .iter()
        .map(|e| eval_exact_rational(e, budget, 0))
        .collect::<Option<Vec<_>>>()?;
    let mut rank = 0usize;
    for col in 0..cols {
        if rank >= rows {
            break;
        }
        let Some(pr) = (rank..rows).find(|&r| !m[r * cols + col].is_zero()) else {
            continue;
        };
        if pr != rank {
            for k in col..cols {
                m.swap(rank * cols + k, pr * cols + k);
            }
        }
        let piv = m[rank * cols + col].clone();
        for r in (rank + 1)..rows {
            let factor = m[r * cols + col].clone() / &piv;
            if factor.is_zero() {
                continue;
            }
            for k in col..cols {
                let sub = &factor * &m[rank * cols + k];
                m[r * cols + k] -= sub;
            }
        }
        rank += 1;
    }
    Some(rank)
}

/// Repeated squaring integer power `A^k` for square matrices.
fn power_matrix(
    n: usize,
    data: &[Expr],
    mut exp: u32,
    budget: &BudgetConfig,
    d: usize,
    steps: &mut usize,
) -> Option<Expr> {
    if n == 0 || n > 10 {
        return None;
    }
    // Identity matrix
    let mut id = vec![Expr::zero(); n * n];
    for i in 0..n {
        id[i * n + i] = Expr::one();
    }
    let mut result = Expr::Matrix {
        rows: n,
        cols: n,
        data: id,
    };
    let mut base = Expr::Matrix {
        rows: n,
        cols: n,
        data: data.to_vec(),
    };
    while exp > 0 {
        if exp & 1 == 1 {
            result = mul_with_matrices(&[result, base.clone()], budget, d, steps)?;
        }
        exp >>= 1;
        if exp > 0 {
            base = mul_with_matrices(&[base.clone(), base], budget, d, steps)?;
        }
    }
    Some(result)
}

/// Real interval with numeric bounds for exact set intersection/union normalization.
#[derive(Debug, Clone)]
pub struct NumInterval {
    pub start: f64,
    pub end: f64,
    pub left_open: bool,
    pub right_open: bool,
    pub start_expr: Expr,
    pub end_expr: Expr,
}

impl NumInterval {
    fn is_empty(&self) -> bool {
        self.start > self.end || (self.start == self.end && (self.left_open || self.right_open))
    }

    fn intersect(&self, other: &NumInterval) -> Option<NumInterval> {
        let (start, left_open, start_expr) = if self.start > other.start {
            (self.start, self.left_open, self.start_expr.clone())
        } else if other.start > self.start {
            (other.start, other.left_open, other.start_expr.clone())
        } else {
            (
                self.start,
                self.left_open || other.left_open,
                self.start_expr.clone(),
            )
        };

        let (end, right_open, end_expr) = if self.end < other.end {
            (self.end, self.right_open, self.end_expr.clone())
        } else if other.end < self.end {
            (other.end, other.right_open, other.end_expr.clone())
        } else {
            (
                self.end,
                self.right_open || other.right_open,
                self.end_expr.clone(),
            )
        };

        let res = NumInterval {
            start,
            end,
            left_open,
            right_open,
            start_expr,
            end_expr,
        };
        if res.is_empty() { None } else { Some(res) }
    }

    fn to_expr(&self) -> Expr {
        Expr::Interval {
            start: Box::new(self.start_expr.clone()),
            end: Box::new(self.end_expr.clone()),
            left_open: self.left_open,
            right_open: self.right_open,
        }
    }
}

fn intersect_interval_lists(a: &[NumInterval], b: &[NumInterval]) -> Vec<NumInterval> {
    let mut out = Vec::new();
    for ia in a {
        for ib in b {
            if let Some(inter) = ia.intersect(ib) {
                out.push(inter);
            }
        }
    }
    normalize_intervals(out)
}

fn normalize_intervals(mut ivs: Vec<NumInterval>) -> Vec<NumInterval> {
    ivs.retain(|i| !i.is_empty());
    ivs.sort_by(|a, b| {
        a.start
            .partial_cmp(&b.start)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.left_open.cmp(&b.left_open))
    });
    let mut merged: Vec<NumInterval> = Vec::with_capacity(ivs.len());
    for iv in ivs {
        if let Some(last) = merged.last_mut() {
            let touches = iv.start < last.end
                || (iv.start == last.end && (!iv.left_open || !last.right_open));
            if touches {
                if iv.end > last.end || (iv.end == last.end && !iv.right_open) {
                    last.end = iv.end;
                    last.right_open = iv.right_open;
                    last.end_expr = iv.end_expr;
                }
                continue;
            }
        }
        merged.push(iv);
    }
    merged
}

/// Convert a univariate inequality or conjunction of inequalities (including `|z|`) into a Set `Expr`
/// (e.g., `-2 <= x <= 7` -> `[-2, 7]`, `1 <= |z| <= 3/2` -> `[-3/2, -1] U [1, 3/2]`, `0 < f_x < 1` -> `(0, 1)`).
pub fn relation_to_set(expr: &Expr, budget: &BudgetConfig) -> Option<Expr> {
    let unwrapped = expr.unwrap_undefined_funcs();
    let free = unwrapped.free_symbols();
    if free.len() != 1 {
        return None;
    }
    let var = free.into_iter().next().unwrap();

    let rels: Vec<&Expr> = match &unwrapped {
        Expr::And(v) => v.iter().collect(),
        r @ Expr::Relation { .. } => vec![r],
        _ => return None,
    };

    let mut current: Vec<NumInterval> = vec![NumInterval {
        start: f64::NEG_INFINITY,
        end: f64::INFINITY,
        left_open: true,
        right_open: true,
        start_expr: Expr::Const(MathConst::NegInfinity),
        end_expr: Expr::Const(MathConst::Infinity),
    }];

    for rel in rels {
        let ivs = single_relation_to_intervals(rel, &var, budget)?;
        current = intersect_interval_lists(&current, &ivs);
    }

    if current.is_empty() {
        Some(Expr::EmptySet)
    } else if current.len() == 1 {
        Some(current[0].to_expr())
    } else {
        Some(Expr::Union(current.iter().map(|i| i.to_expr()).collect()))
    }
}

fn single_relation_to_intervals(rel: &Expr, var: &str, budget: &BudgetConfig) -> Option<Vec<NumInterval>> {
    let Expr::Relation { op, lhs, rhs } = rel else {
        return None;
    };

    // Case 1: Direct `|var| op const` or `const op |var|`
    if let Some(ivs) = match_abs_var_relation(*op, lhs, rhs, var, budget) {
        return Some(ivs);
    }
    if let Some(ivs) = match_abs_var_relation(op.flip(), rhs, lhs, var, budget) {
        return Some(ivs);
    }

    // Case 2: Linear relation `a * var + b op 0` where diff = lhs - rhs
    let diff = Expr::Add(vec![(**lhs).clone(), Expr::Neg(Box::new((**rhs).clone()))]);
    let mut env0 = HashMap::new();
    env0.insert(var.to_string(), 0.0);
    let mut env1 = HashMap::new();
    env1.insert(var.to_string(), 1.0);
    let mut env2 = HashMap::new();
    env2.insert(var.to_string(), 2.0);
    let mut env_neg = HashMap::new();
    env_neg.insert(var.to_string(), -1.5);

    let y0 = eval_real(&diff, &env0, 0, budget.max_depth)?;
    let y1 = eval_real(&diff, &env1, 0, budget.max_depth)?;
    let y2 = eval_real(&diff, &env2, 0, budget.max_depth)?;
    let yn = eval_real(&diff, &env_neg, 0, budget.max_depth)?;

    let slope = y1 - y0;
    // Verify linearity at x=2 and x=-1.5
    if (y2 - (y0 + 2.0 * slope)).abs() > 1e-9 || (yn - (y0 - 1.5 * slope)).abs() > 1e-9 {
        return None;
    }
    if slope.abs() < 1e-12 {
        return None;
    }

    // Solve `slope * x + y0 op 0` -> `x op' (-y0 / slope)`
    let bound = -y0 / slope;
    let bound_expr = if let (Expr::Symbol(s), other) | (other, Expr::Symbol(s)) = (&**lhs, &**rhs) {
        if s == var {
            other.clone()
        } else {
            Expr::Float(bound, format!("{}", bound))
        }
    } else {
        Expr::Float(bound, format!("{}", bound))
    };

    let eff_op = if slope < 0.0 { op.flip() } else { *op };
    let ivs = match eff_op {
        RelOp::Lt => vec![NumInterval {
            start: f64::NEG_INFINITY,
            end: bound,
            left_open: true,
            right_open: true,
            start_expr: Expr::Const(MathConst::NegInfinity),
            end_expr: bound_expr,
        }],
        RelOp::Le => vec![NumInterval {
            start: f64::NEG_INFINITY,
            end: bound,
            left_open: true,
            right_open: false,
            start_expr: Expr::Const(MathConst::NegInfinity),
            end_expr: bound_expr,
        }],
        RelOp::Gt => vec![NumInterval {
            start: bound,
            end: f64::INFINITY,
            left_open: true,
            right_open: true,
            start_expr: bound_expr,
            end_expr: Expr::Const(MathConst::Infinity),
        }],
        RelOp::Ge => vec![NumInterval {
            start: bound,
            end: f64::INFINITY,
            left_open: false,
            right_open: true,
            start_expr: bound_expr,
            end_expr: Expr::Const(MathConst::Infinity),
        }],
        RelOp::Eq => vec![NumInterval {
            start: bound,
            end: bound,
            left_open: false,
            right_open: false,
            start_expr: bound_expr.clone(),
            end_expr: bound_expr,
        }],
        RelOp::Ne => vec![
            NumInterval {
                start: f64::NEG_INFINITY,
                end: bound,
                left_open: true,
                right_open: true,
                start_expr: Expr::Const(MathConst::NegInfinity),
                end_expr: bound_expr.clone(),
            },
            NumInterval {
                start: bound,
                end: f64::INFINITY,
                left_open: true,
                right_open: true,
                start_expr: bound_expr,
                end_expr: Expr::Const(MathConst::Infinity),
            },
        ],
    };
    Some(ivs)
}

fn match_abs_var_relation(
    op: RelOp,
    lhs: &Expr,
    rhs: &Expr,
    var: &str,
    budget: &BudgetConfig,
) -> Option<Vec<NumInterval>> {
    let Expr::Func {
        kind: FuncKind::Abs,
        args,
    } = lhs
    else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    if !matches!(&args[0], Expr::Symbol(s) if s == var) {
        return None;
    }
    let c = eval_real_const(rhs)?;
    let neg_rhs = simplify_basic(Expr::Neg(Box::new(rhs.clone())), budget);
    match op {
        RelOp::Le | RelOp::Lt => {
            let open = op == RelOp::Lt;
            if c < 0.0 || (c == 0.0 && open) {
                return Some(vec![]);
            }
            Some(vec![NumInterval {
                start: -c,
                end: c,
                left_open: open,
                right_open: open,
                start_expr: neg_rhs,
                end_expr: rhs.clone(),
            }])
        }
        RelOp::Ge | RelOp::Gt => {
            let open = op == RelOp::Gt;
            if c <= 0.0 {
                return Some(vec![NumInterval {
                    start: f64::NEG_INFINITY,
                    end: f64::INFINITY,
                    left_open: true,
                    right_open: true,
                    start_expr: Expr::Const(MathConst::NegInfinity),
                    end_expr: Expr::Const(MathConst::Infinity),
                }]);
            }
            Some(vec![
                NumInterval {
                    start: f64::NEG_INFINITY,
                    end: -c,
                    left_open: true,
                    right_open: open,
                    start_expr: Expr::Const(MathConst::NegInfinity),
                    end_expr: neg_rhs,
                },
                NumInterval {
                    start: c,
                    end: f64::INFINITY,
                    left_open: open,
                    right_open: true,
                    start_expr: rhs.clone(),
                    end_expr: Expr::Const(MathConst::Infinity),
                },
            ])
        }
        _ => None,
    }
}
