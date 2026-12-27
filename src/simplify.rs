//! Bounded algebraic simplifier, matrix arithmetic evaluator, and relation-to-set solver.

use crate::ast::{Expr, FuncKind, MathConst, RelOp};
use crate::config::BudgetConfig;
use crate::numeric::{eval_exact_rational, eval_real_const};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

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

            // Propagate NaN / ComplexInfinity before folding
            if flat.iter().any(|e| matches!(e, Expr::Const(MathConst::NaN))) {
                return Expr::Const(MathConst::NaN);
            }
            if flat
                .iter()
                .any(|e| matches!(e, Expr::Const(MathConst::ComplexInfinity)))
            {
                return Expr::Const(MathConst::ComplexInfinity);
            }

            // Fold exact rational constants (within BigInt bit budget)
            let mut const_sum = BigRational::zero();
            let mut has_const = false;
            let mut rest = Vec::new();
            for item in flat {
                match item {
                    Expr::Int(n) => {
                        let cand = &const_sum + BigRational::from_integer(n.clone());
                        if cand.numer().bits() <= budget.max_bigint_bits
                            && cand.denom().bits() <= budget.max_bigint_bits
                        {
                            const_sum = cand;
                            has_const = true;
                        } else {
                            rest.push(Expr::Int(n));
                        }
                    }
                    Expr::Rational(r) => {
                        let cand = &const_sum + &r;
                        if cand.numer().bits() <= budget.max_bigint_bits
                            && cand.denom().bits() <= budget.max_bigint_bits
                        {
                            const_sum = cand;
                            has_const = true;
                        } else {
                            rest.push(Expr::Rational(r));
                        }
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
            rest.sort_by(Expr::cmp_structural);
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

            // Propagate NaN / Infinity / ComplexInfinity before applying zero-annihilation! (P0-09)
            let has_nan = flat.iter().any(|e| e.contains_nan_or_zoo());
            let has_inf = flat.iter().any(|e| e.contains_infinity());
            let has_zero = flat.iter().any(|e| e.is_zero());
            if flat.iter().any(|e| matches!(e, Expr::Const(MathConst::NaN))) {
                return Expr::Const(MathConst::NaN);
            }
            if has_zero && (has_nan || has_inf) {
                return Expr::Const(MathConst::NaN);
            }
            if has_nan {
                return Expr::Const(MathConst::ComplexInfinity);
            }

            // Fold exact rational constants (careful: do NOT swallow Percent marker or exceed bit budget!)
            let mut const_prod = BigRational::one();
            let mut has_const = false;
            let mut rest = Vec::new();
            for item in flat {
                match item {
                    Expr::Int(n) => {
                        if n.is_zero() {
                            return Expr::zero();
                        }
                        let cand = &const_prod * BigRational::from_integer(n.clone());
                        if cand.numer().bits() <= budget.max_bigint_bits
                            && cand.denom().bits() <= budget.max_bigint_bits
                        {
                            const_prod = cand;
                            has_const = true;
                        } else {
                            rest.push(Expr::Int(n));
                        }
                    }
                    Expr::Rational(r) => {
                        if r.is_zero() {
                            return Expr::zero();
                        }
                        let cand = &const_prod * &r;
                        if cand.numer().bits() <= budget.max_bigint_bits
                            && cand.denom().bits() <= budget.max_bigint_bits
                        {
                            const_prod = cand;
                            has_const = true;
                        } else {
                            rest.push(Expr::Rational(r));
                        }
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
            rest.sort_by(Expr::cmp_structural);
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
            if a.contains_nan_or_zoo() || b.contains_nan_or_zoo() {
                return Expr::Const(MathConst::NaN);
            }
            // Dispatch matrix powers BEFORE scalar exponent-zero identity (`A^0 = I`, not `1`! P1-15)
            if let Expr::Matrix { rows, cols, data } = &a {
                if *rows == *cols && rows.checked_mul(*cols) == Some(data.len()) {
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
                return Expr::Pow(Box::new(a), Box::new(b));
            }
            if let Expr::Int(ref e) = b {
                if e.is_one() {
                    return a;
                }
                if e.is_zero()
                    && !a.is_zero()
                    && !matches!(
                        a,
                        Expr::Const(
                            MathConst::Infinity
                                | MathConst::NegInfinity
                                | MathConst::ComplexInfinity
                                | MathConst::NaN
                        )
                    )
                {
                    return Expr::one();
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
                if rows.checked_mul(cols) != Some(data.len()) {
                    return Expr::Transpose(Box::new(Expr::Matrix { rows, cols, data }));
                }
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
    let max_mat_nodes = budget.max_ast_nodes.saturating_mul(2);
    for f in &factors[1..] {
        if *steps >= budget.max_rewrite_steps {
            return None;
        }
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
                if c1 != r2
                    || r1.checked_mul(c1) != Some(d1.len())
                    || r2.checked_mul(c2) != Some(d2.len())
                    || r1.checked_mul(c2).is_none_or(|cells| cells > 256)
                {
                    return None;
                }
                // Guard against exponential symbolic AST blowup across chained matrix products (P0-08)
                let est_nodes: usize = d1
                    .iter()
                    .map(|e| e.node_count_capped(max_mat_nodes))
                    .sum::<usize>()
                    .saturating_mul(c2.max(1))
                    .saturating_add(
                        d2.iter()
                            .map(|e| e.node_count_capped(max_mat_nodes))
                            .sum::<usize>()
                            .saturating_mul(r1.max(1)),
                    );
                if est_nodes > max_mat_nodes {
                    return None;
                }
                let mut out = Vec::with_capacity(r1 * c2);
                let mut total_out_nodes = 0usize;
                for i in 0..r1 {
                    for j in 0..c2 {
                        if *steps >= budget.max_rewrite_steps {
                            return None;
                        }
                        let mut sum_terms = Vec::with_capacity(c1);
                        for k in 0..c1 {
                            sum_terms.push(Expr::Mul(vec![
                                d1[i * c1 + k].clone(),
                                d2[k * c2 + j].clone(),
                            ]));
                        }
                        let cell = simplify_inner(Expr::Add(sum_terms), budget, d, steps);
                        total_out_nodes = total_out_nodes
                            .saturating_add(cell.node_count_capped(max_mat_nodes));
                        if total_out_nodes > max_mat_nodes {
                            return None;
                        }
                        out.push(cell);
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
            ) => {
                if rows.checked_mul(cols) != Some(data.len()) {
                    return None;
                }
                let s_nodes = scalar.node_count_capped(max_mat_nodes);
                let existing_nodes: usize = data
                    .iter()
                    .map(|e| e.node_count_capped(max_mat_nodes))
                    .sum();
                if s_nodes
                    .saturating_mul(data.len())
                    .saturating_add(existing_nodes)
                    > max_mat_nodes
                {
                    return None;
                }
                let mut total_out_nodes = 0usize;
                let mut out_data = Vec::with_capacity(data.len());
                for x in data {
                    if *steps >= budget.max_rewrite_steps {
                        return None;
                    }
                    let cell = simplify_inner(Expr::Mul(vec![scalar.clone(), x]), budget, d, steps);
                    total_out_nodes = total_out_nodes
                        .saturating_add(cell.node_count_capped(max_mat_nodes));
                    if total_out_nodes > max_mat_nodes {
                        return None;
                    }
                    out_data.push(cell);
                }
                Expr::Matrix {
                    rows,
                    cols,
                    data: out_data,
                }
            }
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
        if self.is_empty() {
            return Expr::EmptySet;
        }
        // Canonicalize closed degenerate singleton `[a, a]` to `FiniteSet([a])` so `2x = 2 == {1}`!
        if !self.left_open
            && !self.right_open
            && self.start == self.end
            && self.start.is_finite()
        {
            return Expr::FiniteSet(vec![self.start_expr.clone()]);
        }
        Expr::Interval {
            start: Box::new(self.start_expr.clone()),
            end: Box::new(self.end_expr.clone()),
            left_open: self.left_open,
            right_open: self.right_open,
        }
    }
}

fn eval_interval_endpoint(e: &Expr) -> Option<f64> {
    match e {
        Expr::Const(MathConst::Infinity) => Some(f64::INFINITY),
        Expr::Const(MathConst::NegInfinity) => Some(f64::NEG_INFINITY),
        Expr::Neg(inner) if matches!(inner.as_ref(), Expr::Const(MathConst::Infinity)) => {
            Some(f64::NEG_INFINITY)
        }
        Expr::Neg(inner) if matches!(inner.as_ref(), Expr::Const(MathConst::NegInfinity)) => {
            Some(f64::INFINITY)
        }
        _ => eval_real_const(e),
    }
}

fn collect_interval_leaves(expr: &Expr, out: &mut Vec<NumInterval>) -> bool {
    match expr {
        Expr::EmptySet => true,
        Expr::Interval {
            start,
            end,
            left_open,
            right_open,
        } => {
            let (Some(s), Some(e)) = (eval_interval_endpoint(start), eval_interval_endpoint(end))
            else {
                return false;
            };
            if s.is_nan() || e.is_nan() {
                return false;
            }
            out.push(NumInterval {
                start: s,
                end: e,
                left_open: *left_open,
                right_open: *right_open,
                start_expr: (**start).clone(),
                end_expr: (**end).clone(),
            });
            true
        }
        Expr::Union(items) => items.iter().all(|it| collect_interval_leaves(it, out)),
        _ => false,
    }
}

/// Canonicalize unions of real intervals (e.g. `[0, 1] U [1, 2]` -> `[0, 2]`) and closed/half-open
/// degenerate intervals (`[1, 1]` -> `{1}`, `[1, 1)` -> `EmptySet`). Leaves bare open `(a, b)`
/// untouched so ordered pairs like `(3, 1)` are never collapsed to `EmptySet`.
pub fn normalize_interval_set(expr: &Expr) -> Option<Expr> {
    match expr {
        Expr::Union(_) => {}
        Expr::Interval {
            left_open: false, ..
        }
        | Expr::Interval {
            right_open: false, ..
        } => {}
        _ => return None,
    }
    let mut ivs = Vec::new();
    if !collect_interval_leaves(expr, &mut ivs) {
        return None;
    }
    let merged = normalize_intervals(ivs);
    if merged.is_empty() {
        Some(Expr::EmptySet)
    } else if merged.len() == 1 {
        Some(merged[0].to_expr())
    } else {
        Some(Expr::Union(merged.iter().map(|i| i.to_expr()).collect()))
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

/// Prove whether a list of piecewise branch conditions (with at most one terminal `None` fallback)
/// are pairwise disjoint on the real line (fixes P1-16 while preserving valid disjoint reordering!).
pub fn conditions_pairwise_disjoint(conds: &[Option<&Expr>], budget: &BudgetConfig) -> bool {
    // An `otherwise` (None) branch MUST remain terminal so it cannot shadow earlier branches!
    if conds.len() >= 2 && conds[..conds.len() - 1].iter().any(|c| c.is_none()) {
        return false;
    }
    let explicit: Vec<&Expr> = conds.iter().filter_map(|c| *c).collect();
    if explicit.len() <= 1 {
        return true;
    }

    let mut common_var: Option<String> = None;
    let mut lists: Vec<Vec<NumInterval>> = Vec::with_capacity(explicit.len());
    for cond in explicit {
        let unwrapped = cond.unwrap_undefined_funcs();
        let free = unwrapped.free_symbols();
        if free.len() != 1 {
            return false;
        }
        let var = free.into_iter().next().unwrap();
        match &common_var {
            None => common_var = Some(var.clone()),
            Some(v) if v != &var => return false,
            _ => {}
        }
        let rels: Vec<&Expr> = match &unwrapped {
            Expr::And(v) => v.iter().collect(),
            r @ Expr::Relation { .. } => vec![r],
            _ => return false,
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
            let Some(ivs) = single_relation_to_intervals(rel, &var, budget) else {
                return false;
            };
            current = intersect_interval_lists(&current, &ivs);
        }
        lists.push(current);
    }

    for i in 0..lists.len() {
        for j in (i + 1)..lists.len() {
            if !intersect_interval_lists(&lists[i], &lists[j]).is_empty() {
                return false;
            }
        }
    }
    true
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

    // Case 2: Exact structural affine extraction `a * var + b op 0` (fixes P1-01 & P1-02).
    // Use exact rational sign/value when available so scaled inequalities like `x / 10^13 > 0` work!
    let diff = Expr::Add(vec![(**lhs).clone(), Expr::Neg(Box::new((**rhs).clone()))]);
    let (a_expr_raw, b_expr_raw) = extract_affine(&diff, var, 0, budget.max_depth)?;
    let a_expr = simplify_basic(a_expr_raw, budget);
    let b_expr = simplify_basic(b_expr_raw, budget);
    let (slope_neg, bound) = if let Some(ra) = eval_exact_rational(&a_expr, budget, 0) {
        if ra.is_zero() {
            return None;
        }
        let b_val = if let Some(rb) = eval_exact_rational(&b_expr, budget, 0) {
            (-rb / &ra).to_f64()?
        } else {
            let intercept = eval_real_const(&b_expr)?;
            let slope = ra.to_f64()?;
            if !intercept.is_finite() || !slope.is_finite() || slope == 0.0 {
                return None;
            }
            -intercept / slope
        };
        if !b_val.is_finite() {
            return None;
        }
        (ra.is_negative(), b_val)
    } else {
        let slope = eval_real_const(&a_expr)?;
        let intercept = eval_real_const(&b_expr)?;
        if !slope.is_finite() || !intercept.is_finite() || slope.abs() < 1e-12 {
            return None;
        }
        (slope < 0.0, -intercept / slope)
    };

    // Solve `slope * x + intercept op 0` -> `x op' (-intercept / slope)`
    let bound_expr = if let (Expr::Symbol(s), other) | (other, Expr::Symbol(s)) = (&**lhs, &**rhs) {
        if s == var && !other.free_symbols().contains(var) {
            other.clone()
        } else {
            simplify_basic(
                Expr::Div(Box::new(Expr::Neg(Box::new(b_expr))), Box::new(a_expr)),
                budget,
            )
        }
    } else {
        simplify_basic(
            Expr::Div(Box::new(Expr::Neg(Box::new(b_expr))), Box::new(a_expr)),
            budget,
        )
    };

    let eff_op = if slope_neg { op.flip() } else { *op };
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
            // `|x| >= 0` is all reals, whereas `|x| > 0` excludes 0 -> `(-oo, 0) U (0, oo)`! (P1-03)
            if c < 0.0 || (c == 0.0 && op == RelOp::Ge) {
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

/// Structurally decompose `expr` into `(a, b)` such that `expr == a * var + b` where neither `a`
/// nor `b` references `var`. Returns `None` for any nonlinear expression (e.g. `x^2`, `x*(x-1)`).
fn extract_affine(expr: &Expr, var: &str, depth: usize, max_depth: usize) -> Option<(Expr, Expr)> {
    if depth > max_depth {
        return None;
    }
    if !expr.free_symbols().contains(var) {
        return Some((Expr::zero(), expr.clone()));
    }
    let d = depth + 1;
    match expr {
        Expr::Symbol(s) if s == var => Some((Expr::one(), Expr::zero())),
        Expr::Neg(inner) => {
            let (a, b) = extract_affine(inner, var, d, max_depth)?;
            Some((Expr::Neg(Box::new(a)), Expr::Neg(Box::new(b))))
        }
        Expr::Add(terms) => {
            let mut a_terms = Vec::with_capacity(terms.len());
            let mut b_terms = Vec::with_capacity(terms.len());
            for t in terms {
                let (a, b) = extract_affine(t, var, d, max_depth)?;
                if !a.is_zero() {
                    a_terms.push(a);
                }
                if !b.is_zero() {
                    b_terms.push(b);
                }
            }
            let a_out = match a_terms.len() {
                0 => Expr::zero(),
                1 => a_terms.pop().unwrap(),
                _ => Expr::Add(a_terms),
            };
            let b_out = match b_terms.len() {
                0 => Expr::zero(),
                1 => b_terms.pop().unwrap(),
                _ => Expr::Add(b_terms),
            };
            Some((a_out, b_out))
        }
        Expr::Mul(factors) => {
            let mut var_factor: Option<(Expr, Expr)> = None;
            let mut const_factors = Vec::new();
            for f in factors {
                if f.free_symbols().contains(var) {
                    if var_factor.is_some() {
                        // Product of two factors containing `var` -> nonlinear!
                        return None;
                    }
                    var_factor = Some(extract_affine(f, var, d, max_depth)?);
                } else {
                    const_factors.push(f.clone());
                }
            }
            let (a, b) = var_factor.unwrap_or((Expr::zero(), Expr::one()));
            if const_factors.is_empty() {
                return Some((a, b));
            }
            let c = if const_factors.len() == 1 {
                const_factors.pop().unwrap()
            } else {
                Expr::Mul(const_factors)
            };
            let new_a = if a.is_zero() {
                Expr::zero()
            } else {
                Expr::Mul(vec![c.clone(), a])
            };
            let new_b = if b.is_zero() {
                Expr::zero()
            } else {
                Expr::Mul(vec![c, b])
            };
            Some((new_a, new_b))
        }
        Expr::Div(num, den) => {
            if den.free_symbols().contains(var) {
                return None;
            }
            let (a, b) = extract_affine(num, var, d, max_depth)?;
            let new_a = if a.is_zero() {
                Expr::zero()
            } else {
                Expr::Div(Box::new(a), den.clone())
            };
            let new_b = if b.is_zero() {
                Expr::zero()
            } else {
                Expr::Div(Box::new(b), den.clone())
            };
            Some((new_a, new_b))
        }
        Expr::Pow(base, exp) => {
            if !exp.free_symbols().contains(var) {
                // Only treat as linear when exponent is EXACTLY 1 (never `1 + 1e-13`)!
                if let Some(r) = eval_exact_rational(exp, &BudgetConfig::default(), 0) {
                    if r.is_one() {
                        return extract_affine(base, var, d, max_depth);
                    }
                }
            }
            None
        }
        _ => None,
    }
}
