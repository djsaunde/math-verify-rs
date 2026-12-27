//! Tiered mathematical equivalence verifier mirroring `math_verify/grader.py` semantics
//! with sub-millisecond deterministic budgets and zero GIL dependency.

use crate::ast::{Expr, MathConst, ParsedItem, RelOp};
use crate::config::VerifyConfig;
use crate::numeric::{
    decimal_str_to_rational, eval_complex, eval_exact_rational, eval_real, eval_real_const,
    float_rounded_eq,
};
use crate::simplify::{relation_to_set, simplify_basic};
use num_complex::Complex64;
use num_rational::BigRational;
use std::collections::HashMap;

/// Verify whether any `(g, t)` pair in `gold x target` matches under `cfg`.
pub fn verify_items(gold: &[ParsedItem], target: &[ParsedItem], cfg: &VerifyConfig) -> bool {
    for g in gold {
        for t in target {
            if compare_single_item(g, t, cfg) {
                return true;
            }
        }
    }
    false
}

pub fn compare_single_item(gold: &ParsedItem, target: &ParsedItem, cfg: &VerifyConfig) -> bool {
    match (gold, target) {
        (ParsedItem::Expr(g), ParsedItem::Expr(t)) => expr_eq(g, t, cfg, 0),
        (ParsedItem::Str(g), ParsedItem::Str(t)) => {
            let gs = g.trim();
            let ts = t.trim();
            !gs.is_empty() && !ts.is_empty() && gs == ts
        }
        _ => false,
    }
}

fn take_first_relation(expr: &Expr) -> &Expr {
    match expr {
        Expr::And(v) if !v.is_empty() => &v[0],
        other => other,
    }
}

fn take_last_relation(expr: &Expr) -> &Expr {
    match expr {
        Expr::And(v) if !v.is_empty() => take_last_relation(v.last().unwrap()),
        other => other,
    }
}

fn relation_lhs_rhs(expr: &Expr) -> Option<(&Expr, &Expr, RelOp)> {
    match expr {
        Expr::Relation { op, lhs, rhs } => Some((lhs, rhs, *op)),
        _ => None,
    }
}

fn unwrap_pct(expr: &Expr) -> (&Expr, bool) {
    match expr {
        Expr::Percent(inner) => (inner, true),
        other => (other, false),
    }
}

fn is_atomic_number(expr: &Expr) -> bool {
    let (inner, _) = unwrap_pct(expr);
    matches!(inner, Expr::Int(_) | Expr::Rational(_) | Expr::Float(_, _))
}

fn is_atomic_float(expr: &Expr) -> bool {
    let (inner, _) = unwrap_pct(expr);
    matches!(inner, Expr::Float(_, _))
}

fn is_atomic_int(expr: &Expr) -> bool {
    let (inner, _) = unwrap_pct(expr);
    matches!(inner, Expr::Int(_))
}

/// Core equivalence comparator mirroring `grader.py::sympy_expr_eq`.
pub fn expr_eq(gold_in: &Expr, pred_in: &Expr, cfg: &VerifyConfig, depth: usize) -> bool {
    if depth > cfg.budget.max_depth {
        return false;
    }
    let d = depth + 1;

    let mut gold = gold_in.clone();
    let mut pred = pred_in.clone();

    // 1. Non-strict variable renaming (`f(x) == f(y)` when `strict=False`)
    if !cfg.strict {
        let g_vars: Vec<String> = gold.free_symbols().into_iter().collect();
        let p_vars: Vec<String> = pred.free_symbols().into_iter().collect();
        if !g_vars.is_empty() && g_vars.len() == p_vars.len() && g_vars != p_vars {
            let map: HashMap<String, String> =
                p_vars.into_iter().zip(g_vars.into_iter()).collect();
            pred = pred.substitute_symbols(&map);
        }
    }

    // 2. Assignment & equation chain unwrapping (asymmetric, matching grader.py)
    let is_gold_assign = gold.is_assignment_relation();
    let is_pred_assign = pred.is_assignment_relation();
    let is_gold_eq = gold.is_equation();
    let is_pred_eq = pred.is_equation();

    if is_gold_assign {
        if let (Some((flhs, _, _)), Some((_, lrhs, _))) = (
            relation_lhs_rhs(take_first_relation(&gold)),
            relation_lhs_rhs(take_last_relation(&gold)),
        ) {
            gold = Expr::Relation {
                op: RelOp::Eq,
                lhs: Box::new(flhs.clone()),
                rhs: Box::new(lrhs.clone()),
            };
        }
    }
    if is_pred_assign {
        if let (Some((flhs, _, _)), Some((_, lrhs, _))) = (
            relation_lhs_rhs(take_first_relation(&pred)),
            relation_lhs_rhs(take_last_relation(&pred)),
        ) {
            pred = Expr::Relation {
                op: RelOp::Eq,
                lhs: Box::new(flhs.clone()),
                rhs: Box::new(lrhs.clone()),
            };
        }
    }

    if is_pred_eq && !is_gold_eq {
        if let Some((_, rhs, _)) = relation_lhs_rhs(take_last_relation(&pred)) {
            pred = rhs.clone();
        }
    } else if is_gold_assign && !is_pred_eq {
        if let Some((_, rhs, _)) = relation_lhs_rhs(take_last_relation(&gold)) {
            gold = rhs.clone();
        }
    }

    // 3. Relation-to-set asymmetric conversion (`-2 <= x <= 7` vs `[-2, 7]`)
    if gold.is_relation() && pred.is_set_like() {
        if let Some(s) = relation_to_set(&gold, &cfg.budget) {
            gold = s;
        }
    }
    if cfg.allow_set_relation_comp && pred.is_relation() && gold.is_set_like() {
        if let Some(s) = relation_to_set(&pred, &cfg.budget) {
            pred = s;
        }
    }

    // 4. Reject NaN / ComplexInfinity (`zoo`, e.g. `12:00` -> falls back to string match)
    if gold.contains_nan_or_zoo() || pred.contains_nan_or_zoo() {
        return false;
    }

    // 5. Fast structural equality
    if gold == pred {
        return true;
    }

    // 6. Relations
    if gold.is_relation() && pred.is_relation() {
        return compare_relations(&gold, &pred, cfg, d);
    }

    // 7. Sets, Intervals, Tuples
    if gold.is_set_or_tuple() || pred.is_set_or_tuple() {
        return compare_sets_and_tuples(&gold, &pred, cfg, d);
    }

    // 8. Symbols (`\text{odd}` vs `o*d*d`, `e` vs `E`, `Even` vs `even`)
    if matches!(gold, Expr::Symbol(_)) || matches!(pred, Expr::Symbol(_)) {
        return compare_symbols(&gold, &pred);
    }

    // 9. Matrices & Piecewise
    if matches!(gold, Expr::Matrix { .. }) || matches!(pred, Expr::Matrix { .. }) {
        return compare_matrices(&gold, &pred, cfg, d);
    }
    if matches!(gold, Expr::Piecewise(_)) || matches!(pred, Expr::Piecewise(_)) {
        return compare_piecewise(&gold, &pred, cfg, d);
    }

    // 9b. Indefinite integral equivalence: `\int f(x) dx == F(x) (+ C)` iff `d/dx F(x) == f(x)`!
    if let Some(ok) = compare_indefinite_integral(&gold, &pred, cfg, d) {
        return ok;
    }

    // 10. Percentage / numeric / exact / multi-point probing equivalence
    compare_numeric_or_algebraic(&gold, &pred, cfg, d)
}

fn compare_symbols(gold: &Expr, pred: &Expr) -> bool {
    // Handle Symbol("e") / Symbol("E") vs Const(E)
    if matches!(gold, Expr::Symbol(s) if s.eq_ignore_ascii_case("e"))
        && matches!(pred, Expr::Const(MathConst::E))
    {
        return true;
    }
    if matches!(pred, Expr::Symbol(s) if s.eq_ignore_ascii_case("e"))
        && matches!(gold, Expr::Const(MathConst::E))
    {
        return true;
    }

    // Handle Symbol vs Mul of single-letter symbols (`\text{odd}` vs `o * d * d`)
    if let (Expr::Symbol(s), Expr::Mul(factors)) | (Expr::Mul(factors), Expr::Symbol(s)) =
        (gold, pred)
    {
        let mut concat = String::new();
        let mut all_sym = true;
        for f in factors {
            match f {
                Expr::Symbol(ch) => concat.push_str(ch),
                Expr::Const(MathConst::E) => concat.push('e'),
                Expr::Const(MathConst::I) => concat.push('i'),
                _ => {
                    all_sym = false;
                    break;
                }
            }
        }
        if all_sym {
            // Note: Mul was sorted alphabetically in simplify_basic! Compare sorted chars as well as raw.
            let mut a: Vec<char> = s.to_lowercase().chars().collect();
            let mut b: Vec<char> = concat.to_lowercase().chars().collect();
            a.sort_unstable();
            b.sort_unstable();
            return a == b;
        }
    }

    if let (Expr::Symbol(g), Expr::Symbol(p)) = (gold, pred) {
        let g_norm = if g.len() > 1 {
            g.to_lowercase()
        } else {
            g.clone()
        };
        let p_norm = if p.len() > 1 {
            p.to_lowercase()
        } else {
            p.clone()
        };
        return g_norm == p_norm;
    }

    false
}

fn compare_piecewise(gold: &Expr, pred: &Expr, cfg: &VerifyConfig, d: usize) -> bool {
    let (Expr::Piecewise(gb), Expr::Piecewise(pb)) = (gold, pred) else {
        return false;
    };
    if gb.len() != pb.len() {
        return false;
    }
    let mut used = vec![false; pb.len()];
    for (gv, gc) in gb {
        let mut matched = false;
        for (j, (pv, pc)) in pb.iter().enumerate() {
            if used[j] {
                continue;
            }
            let cond_ok = match (gc, pc) {
                (None, None) => true,
                (Some(a), Some(b)) => expr_eq(a, b, cfg, d),
                _ => false,
            };
            if cond_ok && expr_eq(gv, pv, cfg, d) {
                used[j] = true;
                matched = true;
                break;
            }
        }
        if !matched {
            return false;
        }
    }
    true
}

/// Check equivalence when one side is an indefinite integral `\int f(x) dx` and the other is an
/// antiderivative `F(x)` (optionally `+ C`): verifies `d/dx F(x) == f(x)` via exact dual-number probing!
fn compare_indefinite_integral(
    gold: &Expr,
    pred: &Expr,
    cfg: &VerifyConfig,
    d: usize,
) -> Option<bool> {
    let check_pair = |integ: &Expr, antideriv: &Expr| -> Option<bool> {
        let Expr::Integral {
            var,
            lower: None,
            upper: None,
            body,
        } = integ
        else {
            return None;
        };
        let vname = var.clone().or_else(|| {
            let f = body.free_symbols();
            if f.len() == 1 {
                f.into_iter().next()
            } else {
                None
            }
        })?;
        // Differentiate the candidate antiderivative with respect to `vname`!
        // Any additive integration constant `+ C` automatically vanishes under `d/d(vname)`!
        let deriv = Expr::Derivative {
            var: vname,
            order: 1,
            body: Box::new(antideriv.clone()),
        };
        Some(expr_eq(body, &deriv, cfg, d))
    };

    if let (
        Expr::Integral {
            var: v1,
            lower: None,
            upper: None,
            body: b1,
        },
        Expr::Integral {
            var: v2,
            lower: None,
            upper: None,
            body: b2,
        },
    ) = (gold, pred)
    {
        if v1 == v2 {
            return Some(expr_eq(b1, b2, cfg, d));
        }
    }
    if let Some(res) = check_pair(gold, pred) {
        return Some(res);
    }
    if let Some(res) = check_pair(pred, gold) {
        return Some(res);
    }
    None
}

fn compare_matrices(gold: &Expr, pred: &Expr, cfg: &VerifyConfig, d: usize) -> bool {
    match (gold, pred) {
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
            if r1 != r2 || c1 != c2 || d1.len() != d2.len() {
                return false;
            }
            d1.iter()
                .zip(d2.iter())
                .all(|(a, b)| expr_eq(a, b, cfg, d))
        }
        _ => false,
    }
}

fn compare_relations(gold: &Expr, pred: &Expr, cfg: &VerifyConfig, d: usize) -> bool {
    if let (Expr::And(gv), Expr::And(pv)) = (gold, pred) {
        if gv.len() != pv.len() {
            return false;
        }
        return gv
            .iter()
            .zip(pv.iter())
            .all(|(g, p)| compare_relations(g, p, cfg, d));
    }

    let (Some((gl, gr, gop)), Some((pl, pr, pop))) =
        (relation_lhs_rhs(gold), relation_lhs_rhs(pred))
    else {
        return false;
    };

    // Direct match on both sides (fast path for `f(y) = y`, `F_n = \sum...`)
    if gop == pop && expr_eq(gl, pl, cfg, d) && expr_eq(gr, pr, cfg, d) {
        return true;
    }
    if gop.flip() == pop && expr_eq(gl, pr, cfg, d) && expr_eq(gr, pl, cfg, d) {
        return true;
    }

    // Compare difference forms: `g_diff = gl - gr` vs `p_diff = pl - pr`
    let g_diff = simplify_basic(
        Expr::Add(vec![gl.clone(), Expr::Neg(Box::new(gr.clone()))]),
        &cfg.budget,
    );
    let p_diff = simplify_basic(
        Expr::Add(vec![pl.clone(), Expr::Neg(Box::new(pr.clone()))]),
        &cfg.budget,
    );

    if gop == pop {
        if expr_eq(&g_diff, &p_diff, cfg, d) {
            return true;
        }
        // Check proportional equivalence: `g_diff = k * p_diff`
        // For Eq/Ne: any non-zero real constant `k`; for inequalities: strictly positive `k > 0`.
        let require_positive = !matches!(gop, RelOp::Eq | RelOp::Ne);
        if are_proportional(&g_diff, &p_diff, require_positive, cfg) {
            return true;
        }
    }

    if gop.flip() == pop {
        let neg_p_diff = simplify_basic(Expr::Neg(Box::new(p_diff.clone())), &cfg.budget);
        if expr_eq(&g_diff, &neg_p_diff, cfg, d) {
            return true;
        }
        let require_positive = !matches!(gop, RelOp::Eq | RelOp::Ne);
        if are_proportional(&g_diff, &neg_p_diff, require_positive, cfg) {
            return true;
        }
    }

    // For two equations `gl = gr` and `pl = pr`, check univariate relation_to_set equivalence
    // ONLY when both equations reference the same variable(s) (prevents `n = 4` matching `k = 4` under strict=True!).
    if gop == RelOp::Eq && pop == RelOp::Eq && gold.free_symbols() == pred.free_symbols() {
        if let (Some(gs), Some(ps)) = (
            relation_to_set(gold, &cfg.budget),
            relation_to_set(pred, &cfg.budget),
        ) {
            if compare_sets_and_tuples(&gs, &ps, cfg, d) {
                return true;
            }
        }
    }

    false
}

/// Test whether `a(x) == k * b(x)` for a constant scalar `k != 0` (and `k > 0` if `require_positive`)
/// across multiple deterministic probe points.
fn are_proportional(a: &Expr, b: &Expr, require_positive: bool, cfg: &VerifyConfig) -> bool {
    let mut vars = a.free_symbols();
    vars.extend(b.free_symbols());
    let var_list: Vec<String> = vars.into_iter().collect();

    if var_list.is_empty() {
        let (Some(va), Some(vb)) = (eval_real_const(a), eval_real_const(b)) else {
            return false;
        };
        if va.abs() < 1e-12 && vb.abs() < 1e-12 {
            return true;
        }
        if vb.abs() < 1e-12 {
            return false;
        }
        let k = va / vb;
        return k.is_finite() && k.abs() > 1e-12 && (!require_positive || k > 0.0);
    }

    let mut ratio: Option<f64> = None;
    let mut valid = 0usize;

    for sample_idx in 0..8usize {
        let mut env = HashMap::with_capacity(var_list.len());
        for (v_idx, vname) in var_list.iter().enumerate() {
            // Deterministic irrational-like real test points
            let val = 0.6180339887 * ((sample_idx + 1) as f64)
                + 1.4142135623 * ((v_idx + 1) as f64)
                + 0.13 * (((sample_idx * 7 + v_idx * 13) % 11) as f64);
            env.insert(vname.clone(), val);
        }
        let (Some(va), Some(vb)) = (
            eval_real(a, &env, 0, cfg.budget.max_depth),
            eval_real(b, &env, 0, cfg.budget.max_depth),
        ) else {
            continue;
        };
        if va.abs() < 1e-12 && vb.abs() < 1e-12 {
            continue;
        }
        if vb.abs() < 1e-12 {
            return false;
        }
        let k = va / vb;
        if !k.is_finite() || k.abs() < 1e-12 || (require_positive && k <= 0.0) {
            return false;
        }
        match ratio {
            None => ratio = Some(k),
            Some(prev) => {
                if (k - prev).abs() > 1e-8 * prev.abs().max(1.0) {
                    return false;
                }
            }
        }
        valid += 1;
    }

    valid >= 3
}

fn compare_sets_and_tuples(gold: &Expr, pred: &Expr, cfg: &VerifyConfig, d: usize) -> bool {
    // Wrap non-set/non-tuple into singleton FiniteSet (matching grader.py::sympy_compare_sets)
    let a_set = if gold.is_set_or_tuple() {
        gold.clone()
    } else {
        Expr::FiniteSet(vec![gold.clone()])
    };
    let b_set = if pred.is_set_or_tuple() {
        pred.clone()
    } else {
        Expr::FiniteSet(vec![pred.clone()])
    };

    if a_set == b_set {
        return true;
    }

    match (&a_set, &b_set) {
        (Expr::EmptySet, Expr::EmptySet) => true,

        (
            Expr::Interval {
                start: s1,
                end: e1,
                left_open: lo1,
                right_open: ro1,
            },
            Expr::Interval {
                start: s2,
                end: e2,
                left_open: lo2,
                right_open: ro2,
            },
        ) => lo1 == lo2 && ro1 == ro2 && expr_eq(s1, s2, cfg, d) && expr_eq(e1, e2, cfg, d),

        (Expr::Union(u1), Expr::Union(u2)) => {
            let flat1 = flatten_union(u1);
            let flat2 = flatten_union(u2);
            compare_unordered_list(&flat1, &flat2, cfg, d)
        }

        (Expr::Intersection(i1), Expr::Intersection(i2)) => {
            compare_unordered_list(i1, i2, cfg, d)
        }

        (Expr::SetDiff(a1, b1), Expr::SetDiff(a2, b2)) => {
            expr_eq(a1, a2, cfg, d) && expr_eq(b1, b2, cfg, d)
        }

        // Tuple vs Tuple: strict positional order
        (Expr::Tuple(t1), Expr::Tuple(t2)) => {
            t1.len() == t2.len()
                && t1
                    .iter()
                    .zip(t2.iter())
                    .all(|(x, y)| expr_eq(x, y, cfg, d))
        }

        // FiniteSet vs FiniteSet: order-independent matching (with deduplication & assignment unwrapping!)
        (Expr::FiniteSet(s1), Expr::FiniteSet(s2)) => {
            let u1 = dedup_elements(s1, cfg, d);
            let u2 = dedup_elements(s2, cfg, d);
            if compare_unordered_list(&u1, &u2, cfg, d) {
                return true;
            }
            // Handle `AB=4, CD=5` vs `4, 5` or `a=4, -8, -10` vs `-10, -8, 4`
            let unwrapped1: Vec<Expr> = u1.iter().map(unwrap_eq_elem).collect();
            let unwrapped2: Vec<Expr> = u2.iter().map(unwrap_eq_elem).collect();
            let both_all_assign = u1.iter().all(|e| e.is_assignment_relation())
                && u2.iter().all(|e| e.is_assignment_relation());
            if !both_all_assign && compare_unordered_list(&unwrapped1, &unwrapped2, cfg, d) {
                return true;
            }
            false
        }

        // Tuple vs FiniteSet: `grader.py` treats pred FiniteSet as ordered tuple when gold is Tuple!
        (Expr::Tuple(t1), Expr::FiniteSet(s2)) => {
            t1.len() == s2.len()
                && t1
                    .iter()
                    .zip(s2.iter())
                    .all(|(x, y)| expr_eq(x, y, cfg, d))
        }

        (Expr::FiniteSet(s1), Expr::Tuple(t2)) => {
            if !cfg.strict {
                return s1.len() == t2.len()
                    && s1
                        .iter()
                        .zip(t2.iter())
                        .all(|(x, y)| expr_eq(x, y, cfg, d));
            }
            // Also matches `grader.py` where FiniteSet sorted vs Tuple
            s1.len() == t2.len()
                && s1
                    .iter()
                    .zip(t2.iter())
                    .all(|(x, y)| expr_eq(x, y, cfg, d))
        }

        // Open Interval(a, b) vs 2-element FiniteSet or Tuple (e.g. `(1, 3)` vs `{1, 3}`)
        (
            Expr::Interval {
                start,
                end,
                left_open: true,
                right_open: true,
            },
            Expr::FiniteSet(elems) | Expr::Tuple(elems),
        ) if elems.len() == 2 => {
            let pair = Expr::Tuple(vec![(**start).clone(), (**end).clone()]);
            compare_sets_and_tuples(&pair, &b_set, cfg, d)
        }

        (
            Expr::FiniteSet(elems) | Expr::Tuple(elems),
            Expr::Interval {
                start,
                end,
                left_open: true,
                right_open: true,
            },
        ) if elems.len() == 2 => {
            let pair = Expr::Tuple(vec![(**start).clone(), (**end).clone()]);
            compare_sets_and_tuples(&a_set, &pair, cfg, d)
        }

        _ => false,
    }
}

fn unwrap_eq_elem(e: &Expr) -> Expr {
    if e.is_assignment_relation() {
        if let Some((_, rhs, _)) = relation_lhs_rhs(take_last_relation(e)) {
            return rhs.clone();
        }
    }
    e.clone()
}

fn flatten_union(items: &[Expr]) -> Vec<Expr> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Expr::Union(inner) => out.extend(flatten_union(inner)),
            Expr::EmptySet => {}
            other => out.push(other.clone()),
        }
    }
    out
}

fn dedup_elements(items: &[Expr], cfg: &VerifyConfig, d: usize) -> Vec<Expr> {
    let mut unique: Vec<Expr> = Vec::with_capacity(items.len());
    for item in items {
        if !unique.iter().any(|u| expr_eq(u, item, cfg, d)) {
            unique.push(item.clone());
        }
    }
    unique
}

/// Order-independent 1-to-1 matching for small/medium sets.
fn compare_unordered_list(a: &[Expr], b: &[Expr], cfg: &VerifyConfig, d: usize) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut used = vec![false; b.len()];
    for x in a {
        let mut matched = false;
        for (j, y) in b.iter().enumerate() {
            if !used[j] && expr_eq(x, y, cfg, d) {
                used[j] = true;
                matched = true;
                break;
            }
        }
        if !matched {
            return false;
        }
    }
    true
}

fn compare_numeric_or_algebraic(gold: &Expr, pred: &Expr, cfg: &VerifyConfig, _d: usize) -> bool {
    // 1. Atomic number / percentage rules (exact mirror of `grader.py::sympy_numeric_eq`):
    //    - `28% == 28` -> True (both atomic integer or pct-integer)
    //    - `28% == 0.28` -> True (one is atomic float, evaluated via doit -> 0.28 == 0.28)
    //    - `28/100 == 28` -> False (Rational vs Int, neither is Float or Percent!)
    //    - `1/3 == 0.333` -> True at float_rounding=3, False at float_rounding=4
    if is_atomic_number(gold) || is_atomic_number(pred) {
        if is_atomic_float(gold) || is_atomic_float(pred) {
            if let (Some(ga), Some(pb)) = (eval_real_const(gold), eval_real_const(pred)) {
                if float_rounded_eq(ga, pb, cfg.float_rounding) {
                    return true;
                }
            }
            // Also check exact rational value if decimal literal vs rational
            if let (Some(ra), Some(rb)) = (
                expr_to_exact_or_decimal_rational(gold, cfg),
                expr_to_exact_or_decimal_rational(pred, cfg),
            ) {
                if ra == rb {
                    return true;
                }
            }
            // Fall through if one side has free variables (cannot equal a constant float)
            if !gold.free_symbols().is_empty() || !pred.free_symbols().is_empty() {
                return false;
            }
            return false;
        }

        if is_atomic_int(gold) && is_atomic_int(pred) {
            let (gi, gp) = unwrap_pct(gold);
            let (pi, pp) = unwrap_pct(pred);
            // If either is Percent(Int), `28% == 28` compares the raw integers (matching grader.py lines 155-158)!
            if gp || pp {
                return gi == pi;
            }
            return gi == pi;
        }
    }

    // 2. Exact arbitrary-precision rational check (handles 1/2^99 != 1/2^98 and exact fractions!)
    let g_rat = eval_exact_rational(gold, &cfg.budget, 0);
    let p_rat = eval_exact_rational(pred, &cfg.budget, 0);
    if let (Some(ra), Some(rb)) = (g_rat, p_rat) {
        return ra == rb;
    }

    // 3. Constant numeric evaluation (real & complex)
    let mut vars = gold.free_symbols();
    vars.extend(pred.free_symbols());

    if vars.is_empty() {
        let eff_prec = if contains_limit(gold) || contains_limit(pred) {
            cfg.numeric_precision.min(6)
        } else if contains_calculus(gold) || contains_calculus(pred) {
            cfg.numeric_precision.min(8)
        } else {
            cfg.numeric_precision
        };
        if let (Some(ga), Some(pb)) = (eval_real_const(gold), eval_real_const(pred)) {
            if ga.is_infinite() || pb.is_infinite() {
                return ga == pb;
            }
            return approx_real_eq(ga, pb, eff_prec);
        }
        let empty = HashMap::new();
        if let (Some(ga), Some(pb)) = (
            eval_complex(gold, &empty, 0, cfg.budget.max_depth),
            eval_complex(pred, &empty, 0, cfg.budget.max_depth),
        ) {
            return approx_complex_eq(ga, pb, eff_prec);
        }
        return false;
    }

    // 4. Multi-point probing for expressions with free variables (algebraic, trig, radicals, sums, undefined funcs)
    probe_symbolic_equivalence(gold, pred, &vars.into_iter().collect::<Vec<_>>(), cfg)
}

fn expr_to_exact_or_decimal_rational(expr: &Expr, cfg: &VerifyConfig) -> Option<BigRational> {
    match expr {
        Expr::Float(_, s) => decimal_str_to_rational(s),
        Expr::Percent(inner) => {
            let v = expr_to_exact_or_decimal_rational(inner, cfg)?;
            Some(v / BigRational::from_integer(100.into()))
        }
        other => eval_exact_rational(other, &cfg.budget, 0),
    }
}

fn approx_real_eq(a: f64, b: f64, numeric_precision: usize) -> bool {
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let digits = numeric_precision.clamp(6, 12) as i32;
    let rel_tol = 10_f64.powi(-digits);
    let diff = (a - b).abs();
    let mag = a.abs().max(b.abs());
    if mag == 0.0 {
        return true;
    }
    // Use relative tolerance so `1/2^99` vs `1/2^98` are NOT falsely treated as equal!
    if a == 0.0 || b == 0.0 {
        return diff <= rel_tol;
    }
    diff <= rel_tol * mag
}

fn approx_complex_eq(a: Complex64, b: Complex64, numeric_precision: usize) -> bool {
    if !a.re.is_finite() || !a.im.is_finite() || !b.re.is_finite() || !b.im.is_finite() {
        return false;
    }
    let digits = numeric_precision.clamp(6, 11) as i32;
    let rel_tol = 10_f64.powi(-digits);
    let diff = (a - b).norm();
    let mag = a.norm().max(b.norm());
    if mag == 0.0 {
        return true;
    }
    if a.norm() == 0.0 || b.norm() == 0.0 {
        return diff <= rel_tol;
    }
    diff <= rel_tol * mag
}

/// Evaluate `gold` and `pred` across multiple deterministic positive-real and complex sample points.
/// Handles identities like `tan^2(y) + 1 == sec^2(y)`, `(x+1)^2 == x^2+2x+1`, `1/(3*cbrt(x)^2) == 1/(3*x^(2/3))`,
/// `2*sin(b)*cos(a) == sin(a+b)-sin(a-b)`, and symbolic sums `Sum(F_k F_{n-k-1}, k=0..n-1)`.
fn probe_symbolic_equivalence(
    gold: &Expr,
    pred: &Expr,
    vars: &[String],
    cfg: &VerifyConfig,
) -> bool {
    let has_sum_or_prod = contains_sum_or_prod(gold) || contains_sum_or_prod(pred);

    // Phase A: Positive real test points (works cleanly for real roots like `cbrt(x)`, `x^{2/3}`, `ln(x)`, `|x|`, and integer `n` for sums)
    let mut valid_real = 0usize;
    for s_idx in 0..8usize {
        let mut env = HashMap::with_capacity(vars.len());
        for (v_idx, vname) in vars.iter().enumerate() {
            let val = if has_sum_or_prod {
                // Integer bounds for sums/products (n = 3, 4, 5, 6, ...)
                (3 + ((s_idx + v_idx * 2) % 7)) as f64
            } else {
                // Well-spaced positive irrational-like values in (0.4, 4.0) avoiding 0, 1, pi/2
                0.41731 + 0.3719 * ((s_idx + 1) as f64) + 0.5137 * ((v_idx + 1) as f64)
            };
            env.insert(vname.clone(), val);
        }
        match (
            eval_real(gold, &env, 0, cfg.budget.max_depth),
            eval_real(pred, &env, 0, cfg.budget.max_depth),
        ) {
            (Some(ga), Some(pb)) => {
                if !approx_real_eq(ga, pb, 9) {
                    return false;
                }
                valid_real += 1;
            }
            (Some(_), None) | (None, Some(_)) => {
                // Domain mismatch on this sample; continue unless all fail
            }
            (None, None) => {}
        }
    }
    if valid_real >= 3 {
        return true;
    }

    // Phase B: Complex test points (handles complex-only expressions or expressions undefined on positive reals)
    let mut valid_complex = 0usize;
    for s_idx in 0..6usize {
        let mut env = HashMap::with_capacity(vars.len());
        for (v_idx, vname) in vars.iter().enumerate() {
            let re = 0.531 + 0.419 * ((s_idx + 1) as f64) + 0.317 * ((v_idx + 1) as f64);
            let im = 0.271 + 0.193 * ((s_idx + v_idx + 1) as f64);
            env.insert(vname.clone(), Complex64::new(re, im));
        }
        if let (Some(ga), Some(pb)) = (
            eval_complex(gold, &env, 0, cfg.budget.max_depth),
            eval_complex(pred, &env, 0, cfg.budget.max_depth),
        ) {
            if !approx_complex_eq(ga, pb, 9) {
                return false;
            }
            valid_complex += 1;
        }
    }
    valid_complex >= 3
}

fn contains_limit(expr: &Expr) -> bool {
    match expr {
        Expr::Limit { .. } => true,
        Expr::Neg(a) | Expr::Percent(a) => contains_limit(a),
        Expr::Add(v) | Expr::Mul(v) => v.iter().any(contains_limit),
        Expr::Div(a, b) | Expr::Pow(a, b) => contains_limit(a) || contains_limit(b),
        Expr::Func { args, .. } => args.iter().any(contains_limit),
        _ => false,
    }
}

fn contains_calculus(expr: &Expr) -> bool {
    match expr {
        Expr::Integral { .. } | Expr::Derivative { .. } | Expr::Limit { .. } => true,
        Expr::Neg(a) | Expr::Percent(a) => contains_calculus(a),
        Expr::Add(v) | Expr::Mul(v) => v.iter().any(contains_calculus),
        Expr::Div(a, b) | Expr::Pow(a, b) => contains_calculus(a) || contains_calculus(b),
        Expr::Func { args, .. } => args.iter().any(contains_calculus),
        _ => false,
    }
}

fn contains_sum_or_prod(expr: &Expr) -> bool {
    match expr {
        Expr::Sum { .. } | Expr::Prod { .. } => true,
        Expr::Neg(a) | Expr::Percent(a) => contains_sum_or_prod(a),
        Expr::Add(v) | Expr::Mul(v) | Expr::Tuple(v) | Expr::FiniteSet(v) | Expr::And(v) => {
            v.iter().any(contains_sum_or_prod)
        }
        Expr::Div(a, b) | Expr::Pow(a, b) => contains_sum_or_prod(a) || contains_sum_or_prod(b),
        Expr::Relation { lhs, rhs, .. } => contains_sum_or_prod(lhs) || contains_sum_or_prod(rhs),
        Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
            args.iter().any(contains_sum_or_prod)
        }
        _ => false,
    }
}
