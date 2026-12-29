//! Bounded algebraic simplifier, matrix arithmetic evaluator, and relation-to-set solver.

use crate::ast::{Expr, FuncKind, MathConst, RelOp};
use crate::config::{BudgetConfig, EvalBudget};
use crate::numeric::{
    decimal_str_to_rational, eval_exact_rational, eval_real_const_budgeted,
};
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

fn is_safe_to_cancel(expr: &Expr, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    match expr {
        Expr::Int(_)
        | Expr::Rational(_)
        | Expr::Float(_, _)
        | Expr::Symbol(_)
        | Expr::Const(MathConst::Pi | MathConst::E | MathConst::I | MathConst::EulerGamma) => {
            true
        }
        Expr::Neg(a) | Expr::Percent(a) => is_safe_to_cancel(a, depth + 1),
        Expr::Add(v) | Expr::Mul(v) => v.iter().all(|e| is_safe_to_cancel(e, depth + 1)),
        Expr::Pow(b, e) => {
            matches!(e.as_ref(), Expr::Int(n) if n >= &BigInt::zero())
                && is_safe_to_cancel(b, depth + 1)
        }
        Expr::Func {
            kind:
                FuncKind::Sin
                | FuncKind::Cos
                | FuncKind::Exp
                | FuncKind::Abs
                | FuncKind::Floor
                | FuncKind::Ceil
                | FuncKind::Sinh
                | FuncKind::Cosh
                | FuncKind::Tanh,
            args,
        } => args.iter().all(|e| is_safe_to_cancel(e, depth + 1)),
        Expr::UndefinedFunc { args, .. } => args.iter().all(|e| is_safe_to_cancel(e, depth + 1)),
        _ => false,
    }
}

fn simplify_inner(expr: Expr, budget: &BudgetConfig, depth: usize, steps: &mut usize) -> Expr {
    if depth > budget.max_depth || *steps >= budget.max_rewrite_steps {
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
                Expr::Add(terms) => {
                    let neg_terms = terms
                        .into_iter()
                        .map(|x| simplify_inner(Expr::Neg(Box::new(x)), budget, d, steps))
                        .collect();
                    simplify_inner(Expr::Add(neg_terms), budget, d, steps)
                }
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

            // Cancel exact opposite pairs `(t, -t)` for total, domain-safe terms (O(n log n), budgeted!)
            if *steps < budget.max_rewrite_steps && rest.len() >= 2 {
                *steps = steps.saturating_add(rest.len());
                rest.sort_by(|a, b| {
                    let (ba, sa) = match a {
                        Expr::Neg(inner) => (inner.as_ref(), 0u8),
                        other => (other, 1u8),
                    };
                    let (bb, sb) = match b {
                        Expr::Neg(inner) => (inner.as_ref(), 0u8),
                        other => (other, 1u8),
                    };
                    ba.cmp_structural(bb).then(sa.cmp(&sb))
                });
                let mut cancelled = Vec::with_capacity(rest.len());
                let mut i = 0;
                while i < rest.len() {
                    let base_i = match &rest[i] {
                        Expr::Neg(inner) => inner.as_ref(),
                        other => other,
                    };
                    if is_safe_to_cancel(base_i, 0) {
                        let mut j = i + 1;
                        let mut neg_cnt = usize::from(matches!(&rest[i], Expr::Neg(_)));
                        let mut pos_cnt = 1 - neg_cnt;
                        while j < rest.len() {
                            let (bj, is_neg) = match &rest[j] {
                                Expr::Neg(inner) => (inner.as_ref(), true),
                                other => (other, false),
                            };
                            if bj == base_i {
                                if is_neg {
                                    neg_cnt += 1;
                                } else {
                                    pos_cnt += 1;
                                }
                                j += 1;
                            } else {
                                break;
                            }
                        }
                        let pairs = neg_cnt.min(pos_cnt);
                        if pairs > 0 {
                            for item in &rest[(i + pairs)..(i + neg_cnt)] {
                                cancelled.push(item.clone());
                            }
                            for item in &rest[(i + neg_cnt + pairs)..j] {
                                cancelled.push(item.clone());
                            }
                            i = j;
                            continue;
                        }
                    }
                    cancelled.push(rest[i].clone());
                    i += 1;
                }
                rest = cancelled;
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

            // Preserve matrix multiplication order (non-commutative, including unevaluated `A^17 * B^17`!)
            if flat.iter().any(|e| e.is_matrix_valued()) {
                if flat.iter().any(|e| matches!(e, Expr::Matrix { .. })) {
                    if let Some(m) = mul_with_matrices(&flat, budget, d, steps) {
                        return m;
                    }
                }
                return Expr::Mul(flat);
            }

            // Propagate NaN / Infinity / ComplexInfinity before applying zero-annihilation! (P0-09)
            let has_nan = flat.iter().any(|e| e.contains_nan_or_zoo());
            let has_inf = flat.iter().any(|e| e.contains_infinity());
            let has_limit = flat.iter().any(|e| e.contains_limit_node());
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
            // Keep `0 * lim(...)` unevaluated so finite limits (`0 * lim_{t->0} t`) remain `0`,
            // while infinite limits (`0 * lim_{t->oo} t`) are not prematurely folded to `0`!
            if has_zero && has_limit {
                return Expr::Mul(flat);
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
                if a.is_zero() && *e < BigInt::zero() {
                    // `0^(-k)` is undefined / ComplexInfinity — never let `0 * 0^(-1)` annihilate to `0`!
                    return Expr::Const(MathConst::ComplexInfinity);
                }
                if e.is_zero()
                    && !a.is_zero()
                    && !a.is_matrix_valued()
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
                if rows.checked_mul(cols) != Some(data.len()) || rows > 64 || cols > 64 {
                    return Expr::Transpose(Box::new(Expr::Matrix { rows, cols, data }));
                }
                if rows == 0 || cols == 0 {
                    return Expr::Matrix {
                        rows: cols,
                        cols: rows,
                        data: Vec::new(),
                    };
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
                    if *rows == *cols && rows.checked_mul(*cols) == Some(data.len()) {
                        if let Some(det) = det_matrix(*rows, data, budget, d, steps) {
                            return det;
                        }
                    }
                }
            }
            if kind == FuncKind::Trace && args.len() == 1 {
                if let Expr::Matrix { rows, cols, data } = &args[0] {
                    if *rows == *cols && rows.checked_mul(*cols) == Some(data.len()) && *rows <= 64 {
                        let diag: Vec<Expr> =
                            (0..*rows).map(|i| data[i * (*cols) + i].clone()).collect();
                        return simplify_inner(Expr::Add(diag), budget, d, steps);
                    }
                }
            }
            if kind == FuncKind::Rank && args.len() == 1 {
                if let Expr::Matrix { rows, cols, data } = &args[0] {
                    if rows.checked_mul(*cols) == Some(data.len()) {
                        if let Some(rk) = rank_matrix_exact(*rows, *cols, data, budget) {
                            return Expr::int(rk as i64);
                        }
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
    let (rows, cols, mut acc) = match &terms[0] {
        Expr::Matrix { rows, cols, data }
            if *rows <= 64 && *cols <= 64 && rows.checked_mul(*cols) == Some(data.len()) =>
        {
            (*rows, *cols, data.clone())
        }
        _ => return None,
    };
    for term in &terms[1..] {
        if *steps >= budget.max_rewrite_steps {
            return None;
        }
        match term {
            Expr::Matrix {
                rows: r,
                cols: c,
                data,
            } if *r == rows && *c == cols && r.checked_mul(*c) == Some(data.len()) => {
                for (a, b) in acc.iter_mut().zip(data.iter()) {
                    if *steps >= budget.max_rewrite_steps {
                        return None;
                    }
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
                    || r1 > 64
                    || c1 > 64
                    || c2 > 64
                    || r1.checked_mul(c1) != Some(d1.len())
                    || r2.checked_mul(c2) != Some(d2.len())
                    || r1.checked_mul(c2).is_none_or(|cells| cells > 256)
                {
                    return None;
                }
                if r1 == 0 || c2 == 0 {
                    Expr::Matrix {
                        rows: r1,
                        cols: c2,
                        data: Vec::new(),
                    }
                } else {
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
                // Never distribute a matrix-valued factor (`A^17 * B` != `B * A^17`) as a scalar!
                if scalar.is_matrix_valued() || rows.checked_mul(cols) != Some(data.len()) {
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
    if n == 0 || n > 12 || n.checked_mul(n) != Some(data.len()) || *steps >= budget.max_rewrite_steps {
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

    // Symbolic 2x2 and 3x3 cofactor expansion (node-budgeted to prevent exponential blowup!)
    let max_det_nodes = budget.max_ast_nodes;
    let total_input_nodes: usize = data.iter().map(|e| e.node_count_capped(max_det_nodes)).sum();
    if total_input_nodes.saturating_mul(n) > max_det_nodes {
        return None;
    }
    if n == 2 {
        if *steps >= budget.max_rewrite_steps {
            return None;
        }
        let expr = Expr::Add(vec![
            Expr::Mul(vec![data[0].clone(), data[3].clone()]),
            Expr::Neg(Box::new(Expr::Mul(vec![data[1].clone(), data[2].clone()]))),
        ]);
        let res = simplify_inner(expr, budget, d, steps);
        return if res.node_count_capped(max_det_nodes) <= max_det_nodes {
            Some(res)
        } else {
            None
        };
    }
    if n == 3 {
        let mut terms = Vec::with_capacity(3);
        let mut out_nodes = 0usize;
        for c in 0..3 {
            if *steps >= budget.max_rewrite_steps {
                return None;
            }
            let mut minor = Vec::with_capacity(4);
            for r in 1..3 {
                for k in 0..3 {
                    if k != c {
                        minor.push(data[r * 3 + k].clone());
                    }
                }
            }
            let mdet = det_matrix(2, &minor, budget, d + 1, steps)?;
            out_nodes = out_nodes
                .saturating_add(data[c].node_count_capped(max_det_nodes))
                .saturating_add(mdet.node_count_capped(max_det_nodes));
            if out_nodes > max_det_nodes {
                return None;
            }
            let term = Expr::Mul(vec![data[c].clone(), mdet]);
            terms.push(if c % 2 == 1 { Expr::Neg(Box::new(term)) } else { term });
        }
        let res = simplify_inner(Expr::Add(terms), budget, d, steps);
        return if res.node_count_capped(max_det_nodes) <= max_det_nodes {
            Some(res)
        } else {
            None
        };
    }
    None
}

/// Exact Gauss-Jordan inverse for square rational matrices up to 10x10.
fn invert_matrix_exact(n: usize, data: &[Expr], budget: &BudgetConfig) -> Option<Expr> {
    if n == 0 || n > 10 || n.checked_mul(n) != Some(data.len()) {
        return None;
    }
    let within_bits = |r: &BigRational| -> bool {
        r.numer().bits() <= budget.max_bigint_bits && r.denom().bits() <= budget.max_bigint_bits
    };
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
            if !within_bits(&aug[col * (2 * n) + k]) {
                return None;
            }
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
                if !within_bits(&aug[r * (2 * n) + k]) {
                    return None;
                }
            }
        }
    }

    let mut inv_data = Vec::with_capacity(n * n);
    for r in 0..n {
        for c in 0..n {
            let cell = &aug[r * (2 * n) + n + c];
            if !within_bits(cell) {
                return None;
            }
            inv_data.push(rational_to_expr(cell.clone()));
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
    if rows == 0 || cols == 0 || rows > 12 || cols > 12 || rows.checked_mul(cols) != Some(data.len()) {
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

/// Exact or finite real endpoint for interval algebra (never rounds distinct `BigRational`s into one `f64`!).
#[derive(Debug, Clone)]
pub enum Endpoint {
    NegInf,
    Exact(BigRational),
    Approx(f64),
    PosInf,
}

impl Endpoint {
    fn is_finite(&self) -> bool {
        matches!(self, Endpoint::Exact(_) | Endpoint::Approx(_))
    }

    fn is_zero(&self) -> bool {
        match self {
            Endpoint::Exact(r) => r.is_zero(),
            Endpoint::Approx(f) => *f == 0.0,
            _ => false,
        }
    }

    fn is_negative(&self) -> bool {
        match self {
            Endpoint::NegInf => true,
            Endpoint::Exact(r) => r.is_negative(),
            Endpoint::Approx(f) => *f < 0.0,
            Endpoint::PosInf => false,
        }
    }

    fn neg(&self) -> Endpoint {
        match self {
            Endpoint::NegInf => Endpoint::PosInf,
            Endpoint::PosInf => Endpoint::NegInf,
            Endpoint::Exact(r) => Endpoint::Exact(-r),
            Endpoint::Approx(f) => Endpoint::Approx(-f),
        }
    }

    fn cmp_exact(&self, other: &Self) -> Option<std::cmp::Ordering> {
        use std::cmp::Ordering;
        match (self, other) {
            (Endpoint::NegInf, Endpoint::NegInf) | (Endpoint::PosInf, Endpoint::PosInf) => {
                Some(Ordering::Equal)
            }
            (Endpoint::NegInf, _) | (_, Endpoint::PosInf) => Some(Ordering::Less),
            (Endpoint::PosInf, _) | (_, Endpoint::NegInf) => Some(Ordering::Greater),
            (Endpoint::Exact(a), Endpoint::Exact(b)) => Some(a.cmp(b)),
            (Endpoint::Approx(a), Endpoint::Approx(b)) => a.partial_cmp(b),
            (Endpoint::Exact(r), Endpoint::Approx(f)) => {
                if !f.is_finite() {
                    return None;
                }
                if let Some(rf) = f64_to_exact_rational(*f) {
                    Some(r.cmp(&rf))
                } else {
                    r.to_f64()?.partial_cmp(f)
                }
            }
            (Endpoint::Approx(f), Endpoint::Exact(r)) => {
                if !f.is_finite() {
                    return None;
                }
                if let Some(rf) = f64_to_exact_rational(*f) {
                    Some(rf.cmp(r))
                } else {
                    f.partial_cmp(&r.to_f64()?)
                }
            }
        }
    }

    /// Conservative ordering: exact for `Exact`/`Inf`, but returns `None` when an `Approx`
    /// endpoint lies within the f64 uncertainty band of another endpoint (so `[π, π+1e-20)`
    /// is never collapsed to `EmptySet` and overlapping piecewise branches are never reordered!).
    fn cmp_conservative(&self, other: &Self) -> Option<std::cmp::Ordering> {
        use std::cmp::Ordering;
        match (self, other) {
            (Endpoint::Exact(_), Endpoint::Exact(_))
            | (Endpoint::NegInf, _)
            | (_, Endpoint::NegInf)
            | (Endpoint::PosInf, _)
            | (_, Endpoint::PosInf) => self.cmp_exact(other),
            _ => {
                let fa = match self {
                    Endpoint::Approx(f) => *f,
                    Endpoint::Exact(r) => r.to_f64()?,
                    _ => unreachable!(),
                };
                let fb = match other {
                    Endpoint::Approx(f) => *f,
                    Endpoint::Exact(r) => r.to_f64()?,
                    _ => unreachable!(),
                };
                if !fa.is_finite() || !fb.is_finite() {
                    return None;
                }
                let margin = 1e-11 * (1.0 + fa.abs().max(fb.abs()));
                if fa > fb + margin {
                    Some(Ordering::Greater)
                } else if fa + margin < fb {
                    Some(Ordering::Less)
                } else {
                    None
                }
            }
        }
    }
}

fn f64_to_exact_rational(f: f64) -> Option<BigRational> {
    if !f.is_finite() {
        return None;
    }
    if f == 0.0 {
        return Some(BigRational::zero());
    }
    let bits = f.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mantissa, exp) = if exp_bits == 0 {
        (frac, -1022 - 52)
    } else {
        (frac | (1u64 << 52), exp_bits - 1023 - 52)
    };
    let mut num = BigInt::from(mantissa);
    if neg {
        num = -num;
    }
    if exp >= 0 {
        if exp > 2048 {
            return None;
        }
        Some(BigRational::from_integer(num << (exp as usize)))
    } else {
        let shift = (-exp) as usize;
        if shift > 2048 {
            return None;
        }
        Some(BigRational::new(num, BigInt::from(1u8) << shift))
    }
}

/// Real interval with exact/numeric bounds for sound set intersection/union normalization.
#[derive(Debug, Clone)]
pub struct NumInterval {
    pub start: Endpoint,
    pub end: Endpoint,
    pub left_open: bool,
    pub right_open: bool,
    pub start_expr: Expr,
    pub end_expr: Expr,
}

/// Compare two endpoints conservatively, resolving shared symbolic offsets (`(π + 1/10^12) - π`)
/// via exact symbolic simplification + rational evaluation before declaring them indeterminate!
fn cmp_endpoints_with_symbolic_diff(
    a: &Endpoint,
    a_expr: &Expr,
    b: &Endpoint,
    b_expr: &Expr,
    budget: &BudgetConfig,
) -> Option<std::cmp::Ordering> {
    if let Some(ord) = a.cmp_conservative(b) {
        return Some(ord);
    }
    if a_expr == b_expr {
        return Some(std::cmp::Ordering::Equal);
    }
    let diff = simplify_basic(
        Expr::Add(vec![a_expr.clone(), Expr::Neg(Box::new(b_expr.clone()))]),
        budget,
    );
    if diff.free_symbols().is_empty() && !diff.contains_nan_or_zoo() {
        if let Some(r) = eval_exact_or_dec_rational(&diff, budget, 0) {
            return Some(r.cmp(&BigRational::zero()));
        }
    }
    None
}

impl NumInterval {
    fn full_line() -> Self {
        Self {
            start: Endpoint::NegInf,
            end: Endpoint::PosInf,
            left_open: true,
            right_open: true,
            start_expr: Expr::Const(MathConst::NegInfinity),
            end_expr: Expr::Const(MathConst::Infinity),
        }
    }

    fn is_empty(&self, budget: &BudgetConfig) -> bool {
        match cmp_endpoints_with_symbolic_diff(
            &self.start,
            &self.start_expr,
            &self.end,
            &self.end_expr,
            budget,
        ) {
            Some(std::cmp::Ordering::Greater) => true,
            Some(std::cmp::Ordering::Equal) => self.left_open || self.right_open,
            _ => false,
        }
    }

    fn is_singleton(&self, budget: &BudgetConfig) -> bool {
        !self.left_open
            && !self.right_open
            && self.start.is_finite()
            && cmp_endpoints_with_symbolic_diff(
                &self.start,
                &self.start_expr,
                &self.end,
                &self.end_expr,
                budget,
            ) == Some(std::cmp::Ordering::Equal)
    }

    /// Conservative intersection check for disjointness proofs: returns `true` if the two intervals
    /// MIGHT overlap (including whenever approximate endpoints fall within f64 uncertainty!).
    fn may_overlap(&self, other: &NumInterval, budget: &BudgetConfig) -> bool {
        use std::cmp::Ordering;
        let sep_left = match cmp_endpoints_with_symbolic_diff(
            &self.end,
            &self.end_expr,
            &other.start,
            &other.start_expr,
            budget,
        ) {
            Some(Ordering::Less) => true,
            Some(Ordering::Equal) => self.right_open || other.left_open,
            _ => false,
        };
        if sep_left {
            return false;
        }
        let sep_right = match cmp_endpoints_with_symbolic_diff(
            &other.end,
            &other.end_expr,
            &self.start,
            &self.start_expr,
            budget,
        ) {
            Some(Ordering::Less) => true,
            Some(Ordering::Equal) => other.right_open || self.left_open,
            _ => false,
        };
        !sep_right
    }

    fn intersect(&self, other: &NumInterval, budget: &BudgetConfig) -> Option<NumInterval> {
        use std::cmp::Ordering;
        let (start, left_open, start_expr) = match self.start.cmp_exact(&other.start)? {
            Ordering::Greater => (self.start.clone(), self.left_open, self.start_expr.clone()),
            Ordering::Less => (other.start.clone(), other.left_open, other.start_expr.clone()),
            Ordering::Equal => (
                self.start.clone(),
                self.left_open || other.left_open,
                self.start_expr.clone(),
            ),
        };

        let (end, right_open, end_expr) = match self.end.cmp_exact(&other.end)? {
            Ordering::Less => (self.end.clone(), self.right_open, self.end_expr.clone()),
            Ordering::Greater => (other.end.clone(), other.right_open, other.end_expr.clone()),
            Ordering::Equal => (
                self.end.clone(),
                self.right_open || other.right_open,
                self.end_expr.clone(),
            ),
        };

        let res = NumInterval {
            start,
            end,
            left_open,
            right_open,
            start_expr,
            end_expr,
        };
        if res.is_empty(budget) { None } else { Some(res) }
    }

    fn to_expr(&self, budget: &BudgetConfig) -> Expr {
        if self.is_empty(budget) {
            return Expr::EmptySet;
        }
        // Canonicalize closed degenerate singleton `[a, a]` to `FiniteSet([a])` only on exact equality!
        if self.is_singleton(budget) {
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

fn eval_exact_or_dec_rational(
    e: &Expr,
    budget: &BudgetConfig,
    depth: usize,
) -> Option<BigRational> {
    if depth > budget.max_depth {
        return None;
    }
    let d = depth + 1;
    let check = |r: BigRational| -> Option<BigRational> {
        if r.numer().bits() > budget.max_bigint_bits || r.denom().bits() > budget.max_bigint_bits {
            None
        } else {
            Some(r)
        }
    };
    match e {
        Expr::Float(_, s) => check(decimal_str_to_rational(s)?),
        Expr::Neg(inner) => check(-eval_exact_or_dec_rational(inner, budget, d)?),
        Expr::Percent(inner) => check(
            eval_exact_or_dec_rational(inner, budget, d)?
                / BigRational::from_integer(BigInt::from(100)),
        ),
        Expr::Add(terms) => {
            let mut sum = BigRational::zero();
            for t in terms {
                sum += eval_exact_or_dec_rational(t, budget, d)?;
                if sum.numer().bits() > budget.max_bigint_bits
                    || sum.denom().bits() > budget.max_bigint_bits
                {
                    return None;
                }
            }
            Some(sum)
        }
        Expr::Mul(factors) => {
            let mut prod = BigRational::one();
            for f in factors {
                prod *= eval_exact_or_dec_rational(f, budget, d)?;
                if prod.numer().bits() > budget.max_bigint_bits
                    || prod.denom().bits() > budget.max_bigint_bits
                {
                    return None;
                }
            }
            Some(prod)
        }
        Expr::Div(a, b) => {
            let va = eval_exact_or_dec_rational(a, budget, d)?;
            let vb = eval_exact_or_dec_rational(b, budget, d)?;
            if vb.is_zero() {
                return None;
            }
            check(va / vb)
        }
        other => eval_exact_rational(other, budget, d),
    }
}

fn eval_interval_endpoint(
    e: &Expr,
    budget: &BudgetConfig,
    eb: &mut EvalBudget,
) -> Option<Endpoint> {
    if !eb.tick() {
        return None;
    }
    // Never turn an undefined-function surrogate (`f(0)`) into a concrete interval endpoint!
    if !e.undefined_func_names().is_empty() {
        return None;
    }
    match e {
        Expr::Const(MathConst::Infinity) => Some(Endpoint::PosInf),
        Expr::Const(MathConst::NegInfinity) => Some(Endpoint::NegInf),
        Expr::Neg(inner) if matches!(inner.as_ref(), Expr::Const(MathConst::Infinity)) => {
            Some(Endpoint::NegInf)
        }
        Expr::Neg(inner) if matches!(inner.as_ref(), Expr::Const(MathConst::NegInfinity)) => {
            Some(Endpoint::PosInf)
        }
        _ => {
            // Convert exact rationals AND exact decimal floats (`Float(0.1, "0.1")` -> `1/10`)
            // so `And(x >= 0.1, x <= 1/10)` never empties due to binary float rounding!
            if let Some(r) = eval_exact_or_dec_rational(e, budget, 0) {
                return Some(Endpoint::Exact(r));
            }
            let f = eval_real_const_budgeted(e, budget.max_depth, eb)?;
            if f.is_finite() {
                Some(Endpoint::Approx(f))
            } else {
                None
            }
        }
    }
}

fn collect_interval_leaves(
    expr: &Expr,
    budget: &BudgetConfig,
    eb: &mut EvalBudget,
    out: &mut Vec<NumInterval>,
) -> bool {
    if !eb.tick() {
        return false;
    }
    match expr {
        Expr::EmptySet => true,
        Expr::FiniteSet(elems) => {
            for e in elems {
                let Some(ep) = eval_interval_endpoint(e, budget, eb) else {
                    return false;
                };
                if !ep.is_finite() {
                    return false;
                }
                out.push(NumInterval {
                    start: ep.clone(),
                    end: ep,
                    left_open: false,
                    right_open: false,
                    start_expr: e.clone(),
                    end_expr: e.clone(),
                });
            }
            true
        }
        Expr::Interval {
            start,
            end,
            left_open,
            right_open,
        } => {
            let (Some(s), Some(e)) = (
                eval_interval_endpoint(start, budget, eb),
                eval_interval_endpoint(end, budget, eb),
            ) else {
                return false;
            };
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
        Expr::Union(items) => items
            .iter()
            .all(|it| collect_interval_leaves(it, budget, eb, out)),
        _ => false,
    }
}

fn intervals_to_set_expr(merged: &[NumInterval], budget: &BudgetConfig) -> Expr {
    if merged.is_empty() {
        return Expr::EmptySet;
    }
    if merged.len() == 1 {
        return merged[0].to_expr(budget);
    }
    if merged.iter().all(|iv| iv.is_singleton(budget)) {
        return Expr::FiniteSet(merged.iter().map(|iv| iv.start_expr.clone()).collect());
    }
    Expr::Union(merged.iter().map(|i| i.to_expr(budget)).collect())
}

/// Canonicalize unions of real intervals/finite sets and closed/half-open degenerate intervals,
/// sharing the caller's request-level `EvalBudget`.
pub fn normalize_interval_set_budgeted(
    expr: &Expr,
    budget: &BudgetConfig,
    eb: &mut EvalBudget,
) -> Option<Expr> {
    if !eb.tick() {
        return None;
    }
    if let Expr::Interval {
        start,
        end,
        left_open,
        right_open,
    } = expr
    {
        if *left_open && *right_open {
            return None;
        }
        // Symbolic degenerate intervals: `[x, x]` -> `{x}`, `[x, x)` / `(x, x]` -> `EmptySet`
        if start == end && !start.contains_infinity() && !start.contains_nan_or_zoo() {
            return Some(if !*left_open && !*right_open {
                Expr::FiniteSet(vec![(**start).clone()])
            } else {
                Expr::EmptySet
            });
        }
    } else if !matches!(expr, Expr::Union(_)) {
        return None;
    }

    let mut ivs = Vec::new();
    if !collect_interval_leaves(expr, budget, eb, &mut ivs) {
        return None;
    }
    let merged = normalize_intervals(ivs, budget);
    Some(intervals_to_set_expr(&merged, budget))
}

pub fn normalize_interval_set(expr: &Expr, budget: &BudgetConfig) -> Option<Expr> {
    let mut eb = EvalBudget::from_config(budget, None);
    normalize_interval_set_budgeted(expr, budget, &mut eb)
}

fn intersect_interval_lists_budgeted(
    a: &[NumInterval],
    b: &[NumInterval],
    budget: &BudgetConfig,
    eb: &mut EvalBudget,
) -> Option<Vec<NumInterval>> {
    let mut out = Vec::new();
    for ia in a {
        for ib in b {
            if !eb.tick() || out.len() >= 512 {
                return None;
            }
            if let Some(inter) = ia.intersect(ib, budget) {
                out.push(inter);
            }
        }
    }
    Some(normalize_intervals(out, budget))
}

fn normalize_intervals(mut ivs: Vec<NumInterval>, budget: &BudgetConfig) -> Vec<NumInterval> {
    use std::cmp::Ordering;
    ivs.retain(|i| !i.is_empty(budget));
    ivs.sort_by(|a, b| {
        a.start
            .cmp_exact(&b.start)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.left_open.cmp(&b.left_open))
    });
    let mut merged: Vec<NumInterval> = Vec::with_capacity(ivs.len());
    for iv in ivs {
        if let Some(last) = merged.last_mut() {
            let touches = match iv.start.cmp_exact(&last.end) {
                Some(Ordering::Less) => true,
                Some(Ordering::Equal) => !iv.left_open || !last.right_open,
                _ => false,
            };
            if touches {
                let extend = match iv.end.cmp_exact(&last.end) {
                    Some(Ordering::Greater) => true,
                    Some(Ordering::Equal) => !iv.right_open,
                    _ => false,
                };
                if extend {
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

/// Convert a univariate inequality or conjunction of inequalities (including `|z|`) into a Set `Expr`,
/// sharing the request-level `EvalBudget` so relation comparison can never bypass step limits!
pub fn relation_to_set_budgeted(
    expr: &Expr,
    budget: &BudgetConfig,
    eb: &mut EvalBudget,
) -> Option<Expr> {
    if !eb.tick() {
        return None;
    }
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

    let mut current: Vec<NumInterval> = vec![NumInterval::full_line()];

    for rel in rels {
        let ivs = single_relation_to_intervals(rel, &var, budget, eb)?;
        current = intersect_interval_lists_budgeted(&current, &ivs, budget, eb)?;
    }

    Some(intervals_to_set_expr(&current, budget))
}

pub fn relation_to_set(expr: &Expr, budget: &BudgetConfig) -> Option<Expr> {
    let mut eb = EvalBudget::from_config(budget, None);
    relation_to_set_budgeted(expr, budget, &mut eb)
}

/// Prove whether a list of piecewise branch conditions (with at most one terminal `None` fallback)
/// are pairwise disjoint on the real line (fixes P1-16 while preserving valid disjoint reordering!).
pub fn conditions_pairwise_disjoint(
    conds: &[Option<&Expr>],
    budget: &BudgetConfig,
    eb: &mut EvalBudget,
) -> bool {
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
        if !eb.tick() {
            return false;
        }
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
        let mut current: Vec<NumInterval> = vec![NumInterval::full_line()];
        for rel in rels {
            let Some(ivs) = single_relation_to_intervals(rel, &var, budget, eb) else {
                return false;
            };
            let Some(next) = intersect_interval_lists_budgeted(&current, &ivs, budget, eb) else {
                return false;
            };
            current = next;
        }
        lists.push(current);
    }

    for i in 0..lists.len() {
        for j in (i + 1)..lists.len() {
            if !eb.tick() {
                return false;
            }
            for ia in &lists[i] {
                for ib in &lists[j] {
                    if !eb.tick() {
                        return false;
                    }
                    if ia.may_overlap(ib, budget) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn eval_constant_relation(op: RelOp, val: &Endpoint) -> Option<bool> {
    use std::cmp::Ordering;
    let ord = val.cmp_exact(&Endpoint::Exact(BigRational::zero()))?;
    Some(match op {
        RelOp::Eq => ord == Ordering::Equal,
        RelOp::Ne => ord != Ordering::Equal,
        RelOp::Lt => ord == Ordering::Less,
        RelOp::Le => matches!(ord, Ordering::Less | Ordering::Equal),
        RelOp::Gt => ord == Ordering::Greater,
        RelOp::Ge => matches!(ord, Ordering::Greater | Ordering::Equal),
    })
}

fn single_relation_to_intervals(
    rel: &Expr,
    var: &str,
    budget: &BudgetConfig,
    eb: &mut EvalBudget,
) -> Option<Vec<NumInterval>> {
    if !eb.tick() {
        return None;
    }
    let Expr::Relation { op, lhs, rhs } = rel else {
        return None;
    };

    // Case 1: Direct `|var| op const` or `const op |var|`
    if let Some(ivs) = match_abs_var_relation(*op, lhs, rhs, var, budget, eb) {
        return Some(ivs);
    }
    if let Some(ivs) = match_abs_var_relation(op.flip(), rhs, lhs, var, budget, eb) {
        return Some(ivs);
    }

    // Case 2: Exact structural affine extraction `a * var + b op 0`.
    // Preserves exact `BigRational` (including decimal `0.1` -> `1/10`) bounds!
    let diff = Expr::Add(vec![(**lhs).clone(), Expr::Neg(Box::new((**rhs).clone()))]);
    let (a_expr_raw, b_expr_raw) = extract_affine(&diff, var, 0, budget)?;
    let a_expr = simplify_basic(a_expr_raw, budget);
    let b_expr = simplify_basic(b_expr_raw, budget);
    let (slope_neg, bound) = if let Some(ra) = eval_exact_or_dec_rational(&a_expr, budget, 0) {
        if ra.is_zero() {
            let b_ep = eval_interval_endpoint(&b_expr, budget, eb)?;
            return if eval_constant_relation(*op, &b_ep)? {
                Some(vec![NumInterval::full_line()])
            } else {
                Some(vec![])
            };
        }
        let b_ep = if let Some(rb) = eval_exact_or_dec_rational(&b_expr, budget, 0) {
            let root = -rb / &ra;
            if root.numer().bits() > budget.max_bigint_bits
                || root.denom().bits() > budget.max_bigint_bits
            {
                return None;
            }
            Endpoint::Exact(root)
        } else {
            let intercept = eval_real_const_budgeted(&b_expr, budget.max_depth, eb)?;
            let slope = ra.to_f64()?;
            if !intercept.is_finite() || !slope.is_finite() || slope == 0.0 {
                return None;
            }
            let v = -intercept / slope;
            if !v.is_finite() {
                return None;
            }
            Endpoint::Approx(v)
        };
        (ra.is_negative(), b_ep)
    } else {
        let slope = eval_real_const_budgeted(&a_expr, budget.max_depth, eb)?;
        let intercept = eval_real_const_budgeted(&b_expr, budget.max_depth, eb)?;
        if !slope.is_finite() || !intercept.is_finite() || slope.abs() < 1e-12 {
            return None;
        }
        let v = -intercept / slope;
        if !v.is_finite() {
            return None;
        }
        (slope < 0.0, Endpoint::Approx(v))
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
            start: Endpoint::NegInf,
            end: bound,
            left_open: true,
            right_open: true,
            start_expr: Expr::Const(MathConst::NegInfinity),
            end_expr: bound_expr,
        }],
        RelOp::Le => vec![NumInterval {
            start: Endpoint::NegInf,
            end: bound,
            left_open: true,
            right_open: false,
            start_expr: Expr::Const(MathConst::NegInfinity),
            end_expr: bound_expr,
        }],
        RelOp::Gt => vec![NumInterval {
            start: bound,
            end: Endpoint::PosInf,
            left_open: true,
            right_open: true,
            start_expr: bound_expr,
            end_expr: Expr::Const(MathConst::Infinity),
        }],
        RelOp::Ge => vec![NumInterval {
            start: bound,
            end: Endpoint::PosInf,
            left_open: false,
            right_open: true,
            start_expr: bound_expr,
            end_expr: Expr::Const(MathConst::Infinity),
        }],
        RelOp::Eq => vec![NumInterval {
            start: bound.clone(),
            end: bound,
            left_open: false,
            right_open: false,
            start_expr: bound_expr.clone(),
            end_expr: bound_expr,
        }],
        RelOp::Ne => vec![
            NumInterval {
                start: Endpoint::NegInf,
                end: bound.clone(),
                left_open: true,
                right_open: true,
                start_expr: Expr::Const(MathConst::NegInfinity),
                end_expr: bound_expr.clone(),
            },
            NumInterval {
                start: bound,
                end: Endpoint::PosInf,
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
    eb: &mut EvalBudget,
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
    let c = eval_interval_endpoint(rhs, budget, eb)?;
    if !c.is_finite() {
        return None;
    }
    let neg_c = c.neg();
    let neg_rhs = simplify_basic(Expr::Neg(Box::new(rhs.clone())), budget);
    match op {
        RelOp::Le | RelOp::Lt => {
            let open = op == RelOp::Lt;
            if c.is_negative() || (c.is_zero() && open) {
                return Some(vec![]);
            }
            Some(vec![NumInterval {
                start: neg_c,
                end: c,
                left_open: open,
                right_open: open,
                start_expr: neg_rhs,
                end_expr: rhs.clone(),
            }])
        }
        RelOp::Ge | RelOp::Gt => {
            let open = op == RelOp::Gt;
            if c.is_negative() || (c.is_zero() && op == RelOp::Ge) {
                return Some(vec![NumInterval::full_line()]);
            }
            Some(vec![
                NumInterval {
                    start: Endpoint::NegInf,
                    end: neg_c,
                    left_open: true,
                    right_open: open,
                    start_expr: Expr::Const(MathConst::NegInfinity),
                    end_expr: neg_rhs,
                },
                NumInterval {
                    start: c,
                    end: Endpoint::PosInf,
                    left_open: open,
                    right_open: true,
                    start_expr: rhs.clone(),
                    end_expr: Expr::Const(MathConst::Infinity),
                },
            ])
        }
        RelOp::Eq => {
            if c.is_negative() {
                Some(vec![])
            } else if c.is_zero() {
                Some(vec![NumInterval {
                    start: c.clone(),
                    end: c,
                    left_open: false,
                    right_open: false,
                    start_expr: rhs.clone(),
                    end_expr: rhs.clone(),
                }])
            } else {
                Some(vec![
                    NumInterval {
                        start: neg_c.clone(),
                        end: neg_c,
                        left_open: false,
                        right_open: false,
                        start_expr: neg_rhs.clone(),
                        end_expr: neg_rhs,
                    },
                    NumInterval {
                        start: c.clone(),
                        end: c,
                        left_open: false,
                        right_open: false,
                        start_expr: rhs.clone(),
                        end_expr: rhs.clone(),
                    },
                ])
            }
        }
        RelOp::Ne => {
            if c.is_negative() {
                Some(vec![NumInterval::full_line()])
            } else if c.is_zero() {
                Some(vec![
                    NumInterval {
                        start: Endpoint::NegInf,
                        end: c.clone(),
                        left_open: true,
                        right_open: true,
                        start_expr: Expr::Const(MathConst::NegInfinity),
                        end_expr: rhs.clone(),
                    },
                    NumInterval {
                        start: c,
                        end: Endpoint::PosInf,
                        left_open: true,
                        right_open: true,
                        start_expr: rhs.clone(),
                        end_expr: Expr::Const(MathConst::Infinity),
                    },
                ])
            } else {
                Some(vec![
                    NumInterval {
                        start: Endpoint::NegInf,
                        end: neg_c.clone(),
                        left_open: true,
                        right_open: true,
                        start_expr: Expr::Const(MathConst::NegInfinity),
                        end_expr: neg_rhs.clone(),
                    },
                    NumInterval {
                        start: neg_c,
                        end: c.clone(),
                        left_open: true,
                        right_open: true,
                        start_expr: neg_rhs,
                        end_expr: rhs.clone(),
                    },
                    NumInterval {
                        start: c,
                        end: Endpoint::PosInf,
                        left_open: true,
                        right_open: true,
                        start_expr: rhs.clone(),
                        end_expr: Expr::Const(MathConst::Infinity),
                    },
                ])
            }
        }
    }
}

/// Structurally decompose `expr` into `(a, b)` such that `expr == a * var + b` where neither `a`
/// nor `b` references `var`. Returns `None` for any nonlinear expression (e.g. `x^2`, `x*(x-1)`).
fn extract_affine(
    expr: &Expr,
    var: &str,
    depth: usize,
    budget: &BudgetConfig,
) -> Option<(Expr, Expr)> {
    if depth > budget.max_depth {
        return None;
    }
    if !expr.free_symbols().contains(var) {
        return Some((Expr::zero(), expr.clone()));
    }
    let d = depth + 1;
    match expr {
        Expr::Symbol(s) if s == var => Some((Expr::one(), Expr::zero())),
        Expr::Neg(inner) => {
            let (a, b) = extract_affine(inner, var, d, budget)?;
            Some((Expr::Neg(Box::new(a)), Expr::Neg(Box::new(b))))
        }
        Expr::Add(terms) => {
            let mut a_terms = Vec::with_capacity(terms.len());
            let mut b_terms = Vec::with_capacity(terms.len());
            for t in terms {
                let (a, b) = extract_affine(t, var, d, budget)?;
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
                        return None;
                    }
                    var_factor = Some(extract_affine(f, var, d, budget)?);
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
            let (a, b) = extract_affine(num, var, d, budget)?;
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
                if let Some(r) = eval_exact_rational(exp, budget, 0) {
                    if r.is_one() {
                        return extract_affine(base, var, d, budget);
                    }
                }
            }
            None
        }
        _ => None,
    }
}
