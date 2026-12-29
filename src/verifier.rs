//! Tiered mathematical equivalence verifier mirroring `math_verify/grader.py` semantics
//! with sub-millisecond deterministic budgets and zero GIL dependency.

use crate::ast::{Expr, FuncKind, MathConst, ParsedItem, RelOp};
use crate::config::{EvalBudget, VerifyConfig};
use crate::numeric::{
    decimal_str_to_rational, eval_complex_budgeted, eval_exact_rational, eval_real_budgeted,
    eval_real_const_budgeted, float_rounded_eq, round_rational_to_places,
};
use crate::simplify::{
    conditions_pairwise_disjoint, normalize_interval_set_budgeted, relation_to_set_budgeted,
    simplify_basic,
};
use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::Zero;
use std::borrow::Cow;
use std::collections::HashMap;

/// Verify whether any `(g, t)` pair in `gold x target` matches under `cfg`.
pub fn verify_items(gold: &[ParsedItem], target: &[ParsedItem], cfg: &VerifyConfig) -> bool {
    verify_items_checked(gold, target, cfg).unwrap_or(false)
}

/// Verify with explicit timeout reporting: returns `Err(())` if `cfg.deadline` expired.
pub fn verify_items_checked(
    gold: &[ParsedItem],
    target: &[ParsedItem],
    cfg: &VerifyConfig,
) -> Result<bool, ()> {
    let mut eb = EvalBudget::from_config(&cfg.budget, cfg.deadline);
    if eb.is_timed_out() {
        return Err(());
    }
    let has_invalid_expr_without_colon = |items: &[ParsedItem]| -> bool {
        let has_zoo = items
            .iter()
            .any(|it| matches!(it, ParsedItem::Expr(e) if e.contains_nan_or_zoo()));
        let has_colon_str = items
            .iter()
            .any(|it| matches!(it, ParsedItem::Str(s) if s.contains(':')));
        has_zoo && !has_colon_str
    };
    let reject_str_fallback =
        has_invalid_expr_without_colon(gold) || has_invalid_expr_without_colon(target);

    for g in gold {
        for t in target {
            if eb.is_timed_out() {
                return Err(());
            }
            if reject_str_fallback && matches!((g, t), (ParsedItem::Str(_), ParsedItem::Str(_))) {
                continue;
            }
            if compare_single_item_budgeted(g, t, cfg, &mut eb) {
                if eb.is_timed_out() {
                    return Err(());
                }
                return Ok(true);
            }
            if eb.is_timed_out() {
                return Err(());
            }
        }
    }
    if eb.is_timed_out() {
        return Err(());
    }
    Ok(false)
}

pub fn compare_single_item(gold: &ParsedItem, target: &ParsedItem, cfg: &VerifyConfig) -> bool {
    let mut eb = EvalBudget::from_config(&cfg.budget, cfg.deadline);
    if eb.is_timed_out() {
        return false;
    }
    compare_single_item_budgeted(gold, target, cfg, &mut eb)
}

fn compare_single_item_budgeted(
    gold: &ParsedItem,
    target: &ParsedItem,
    cfg: &VerifyConfig,
    eb: &mut EvalBudget,
) -> bool {
    if eb.is_timed_out() {
        return false;
    }
    match (gold, target) {
        (ParsedItem::Expr(g), ParsedItem::Expr(t)) => {
            expr_eq_inner(g, t, cfg, 0, !cfg.strict, eb)
        }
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
    let mut eb = EvalBudget::from_config(&cfg.budget, cfg.deadline);
    expr_eq_inner(gold_in, pred_in, cfg, depth, !cfg.strict && depth == 0, &mut eb)
}

fn has_explicit_undefined_op(expr: &Expr) -> bool {
    fn walk(expr: &Expr, depth: usize) -> bool {
        if depth > 128 {
            return false;
        }
        let d = depth + 1;
        match expr {
            Expr::Div(_, b) if b.is_zero() => true,
            Expr::Pow(a, b) if a.is_zero() => {
                if let Expr::Int(e) = b.as_ref() {
                    if *e < num_bigint::BigInt::from(0) {
                        return true;
                    }
                }
                walk(a, d) || walk(b, d)
            }
            Expr::Func {
                kind: FuncKind::Gamma,
                args,
            } => {
                if args.len() == 1 {
                    if let Some(v) =
                        eval_real_const_budgeted(&args[0], 32, &mut EvalBudget::unlimited_steps(256))
                    {
                        if v <= 0.0 && v.fract() == 0.0 {
                            return true;
                        }
                    }
                }
                args.iter().any(|a| walk(a, d))
            }
            Expr::Func {
                kind: FuncKind::Ln | FuncKind::Log | FuncKind::Log10,
                args,
            } => {
                (!args.is_empty() && args[0].is_zero()) || args.iter().any(|a| walk(a, d))
            }
            Expr::Func {
                kind: FuncKind::Arg,
                args,
            } => (!args.is_empty() && args[0].is_zero()) || args.iter().any(|a| walk(a, d)),
            Expr::Neg(a) | Expr::Percent(a) | Expr::Transpose(a) => walk(a, d),
            Expr::Add(v)
            | Expr::Mul(v)
            | Expr::Tuple(v)
            | Expr::FiniteSet(v)
            | Expr::Union(v)
            | Expr::Intersection(v)
            | Expr::And(v) => v.iter().any(|x| walk(x, d)),
            Expr::Div(a, b) | Expr::Pow(a, b) | Expr::PlusMinus(a, b) | Expr::SetDiff(a, b) => {
                walk(a, d) || walk(b, d)
            }
            Expr::Interval { start, end, .. } => walk(start, d) || walk(end, d),
            Expr::Relation { lhs, rhs, .. } => walk(lhs, d) || walk(rhs, d),
            Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
                args.iter().any(|x| walk(x, d))
            }
            Expr::Matrix { data, .. } => data.iter().any(|x| walk(x, d)),
            Expr::Piecewise(branches) => branches
                .iter()
                .any(|(v, c)| walk(v, d) || c.as_ref().is_some_and(|cond| walk(cond, d))),
            Expr::Sum {
                lower, upper, body, ..
            }
            | Expr::Prod {
                lower, upper, body, ..
            } => walk(lower, d) || walk(upper, d) || walk(body, d),
            Expr::Derivative { body, .. } => walk(body, d),
            Expr::Integral {
                lower, upper, body, ..
            } => {
                lower.as_deref().is_some_and(|l| walk(l, d))
                    || upper.as_deref().is_some_and(|u| walk(u, d))
                    || walk(body, d)
            }
            Expr::Limit { point, body, .. } => walk(point, d) || walk(body, d),
            _ => false,
        }
    }
    walk(expr, 0)
}

fn expr_eq_inner(
    gold_in: &Expr,
    pred_in: &Expr,
    cfg: &VerifyConfig,
    depth: usize,
    allow_rename: bool,
    eb: &mut EvalBudget,
) -> bool {
    if depth > cfg.budget.max_depth || depth == usize::MAX || eb.is_timed_out() || !eb.tick() {
        return false;
    }

    // Fast path before cloning: reject NaN/zoo/explicit 1/0/Gamma(-k) anywhere in AST (P0-09, #69)
    if gold_in.contains_nan_or_zoo()
        || pred_in.contains_nan_or_zoo()
        || has_explicit_undefined_op(gold_in)
        || has_explicit_undefined_op(pred_in)
    {
        return false;
    }
    if gold_in == pred_in {
        return true;
    }

    let d = depth + 1;
    let mut gold: Cow<'_, Expr> = Cow::Borrowed(gold_in);
    let mut pred: Cow<'_, Expr> = Cow::Borrowed(pred_in);

    // 1. Non-strict variable renaming (`f(x) == f(y)`, `(x, y) == (b, a)` when `strict=False`).
    // Never rename bare known English textual answers (`odd` vs `even`, `yes` vs `no`),
    // and when `g_vars == p_vars`, try identity first so unordered sets `{(x,1),(y,2)} == {(y,2),(x,1)}` aren't scrambled!
    if allow_rename {
        let bare_known_text = matches!(gold.as_ref(), Expr::Symbol(s) if is_known_text_word(s))
            || matches!(pred.as_ref(), Expr::Symbol(s) if is_known_text_word(s));
        if !bare_known_text {
            let g_vars: Vec<String> = gold.free_symbols().into_iter().collect();
            let p_vars: Vec<String> = pred.free_symbols().into_iter().collect();
            if !g_vars.is_empty() && g_vars.len() == p_vars.len() {
                if g_vars == p_vars && expr_eq_inner(gold_in, pred_in, cfg, d, false, eb) {
                    return true;
                }
                let map = infer_symbol_bijection(&gold, &pred, p_vars.len()).unwrap_or_else(|| {
                    if g_vars != p_vars {
                        p_vars.into_iter().zip(g_vars.into_iter()).collect()
                    } else {
                        HashMap::new()
                    }
                });
                if !map.is_empty() && map.iter().any(|(k, v)| k != v) {
                    pred = Cow::Owned(pred.substitute_symbols(&map));
                }
            }
        }
    }

    // 2. Relation-to-set conversion BEFORE assignment/equation unwrapping when the opposite side is a set
    // (fixes `|x| = 1` vs `{1}` / `{-1, 1}` AND reverse `allow_set_relation_comp` `{1}` vs `2x = 2`!)
    if gold.is_relation() && pred.is_set_like() {
        if let Some(s) = relation_to_set_budgeted(&gold, &cfg.budget, eb) {
            gold = Cow::Owned(s);
        }
    }
    if cfg.allow_set_relation_comp && pred.is_relation() && gold.is_set_like() {
        if let Some(s) = relation_to_set_budgeted(&pred, &cfg.budget, eb) {
            pred = Cow::Owned(s);
        }
    }

    // 3. Assignment & equation chain unwrapping (asymmetric, matching grader.py, with strict consistency checks)
    if let (Some(g_chain), Some(p_chain)) = (
        extract_eq_chain_members(&gold),
        extract_eq_chain_members(&pred),
    ) {
        let gu = dedup_elements(&g_chain, cfg, d, eb);
        let pu = dedup_elements(&p_chain, cfg, d, eb);
        if compare_unordered_list(&gu, &pu, cfg, d, eb) {
            return true;
        }
        let g_has_sym_mid = g_chain[1..g_chain.len() - 1]
            .iter()
            .any(|e| !e.free_symbols().is_empty());
        let p_has_sym_mid = p_chain[1..p_chain.len() - 1]
            .iter()
            .any(|e| !e.free_symbols().is_empty());
        if g_has_sym_mid || p_has_sym_mid {
            return false;
        }
    }

    let is_gold_assign = gold.is_assignment_relation();
    let is_pred_assign = pred.is_assignment_relation();
    let is_gold_eq = gold.is_equation();
    let is_pred_eq = pred.is_equation();

    let gold_free_orig = gold.free_symbols();
    let pred_free_orig = pred.free_symbols();

    if is_gold_assign {
        if !validate_assignment_chain(&gold, &pred_free_orig, is_pred_eq, cfg, d, eb) {
            return false;
        }
        if let (Some((flhs, _, _)), Some((_, lrhs, _))) = (
            relation_lhs_rhs(take_first_relation(&gold)),
            relation_lhs_rhs(take_last_relation(&gold)),
        ) {
            gold = Cow::Owned(Expr::Relation {
                op: RelOp::Eq,
                lhs: Box::new(flhs.clone()),
                rhs: Box::new(lrhs.clone()),
            });
        }
    }
    if is_pred_assign {
        if !validate_assignment_chain(&pred, &gold_free_orig, is_gold_eq, cfg, d, eb) {
            return false;
        }
        if let (Some((flhs, _, _)), Some((_, lrhs, _))) = (
            relation_lhs_rhs(take_first_relation(&pred)),
            relation_lhs_rhs(take_last_relation(&pred)),
        ) {
            pred = Cow::Owned(Expr::Relation {
                op: RelOp::Eq,
                lhs: Box::new(flhs.clone()),
                rhs: Box::new(lrhs.clone()),
            });
        }
    }

    if is_pred_eq && !is_gold_eq && pred.is_connected_eq_chain() {
        let can_unwrap = if is_pred_assign {
            true
        } else {
            equation_is_consistent(&pred, cfg, d, eb)
        };
        if can_unwrap {
            if let Some((_, rhs, _)) = relation_lhs_rhs(take_last_relation(&pred)) {
                pred = Cow::Owned(rhs.clone());
            }
        }
    } else if is_gold_assign && !is_pred_eq {
        if let Some((_, rhs, _)) = relation_lhs_rhs(take_last_relation(&gold)) {
            gold = Cow::Owned(rhs.clone());
        }
    }

    // Re-check relation-to-set after unwrapping `z \in [-3/2, -1] U [1, 3/2]` -> `[-3/2, -1] U [1, 3/2]`!
    if gold.is_relation() && pred.is_set_like() {
        if let Some(s) = relation_to_set_budgeted(&gold, &cfg.budget, eb) {
            gold = Cow::Owned(s);
        }
    }
    if cfg.allow_set_relation_comp && pred.is_relation() && gold.is_set_like() {
        if let Some(s) = relation_to_set_budgeted(&pred, &cfg.budget, eb) {
            pred = Cow::Owned(s);
        }
    }

    // 4. Reject NaN / ComplexInfinity anywhere in the rewritten AST
    let (gold, pred) = (gold.as_ref(), pred.as_ref());
    if gold.contains_nan_or_zoo() || pred.contains_nan_or_zoo() {
        return false;
    }

    // 5. Fast structural equality after rewrites
    if gold == pred {
        return true;
    }

    // 6. Relations
    if gold.is_relation() && pred.is_relation() {
        return compare_relations(gold, pred, cfg, d, eb);
    }

    // 7. Sets, Intervals, Tuples
    if gold.is_set_or_tuple() || pred.is_set_or_tuple() {
        return compare_sets_and_tuples(gold, pred, cfg, d, eb);
    }

    // 8. Matrices & matrix-scalar ops (`det`, `tr`, `rank`, `A^T`, `A + A`, `2 * A`) & Piecewise
    let mut g_owned = None;
    let mut p_owned = None;
    if gold.contains_matrix_op() || pred.contains_matrix_op() {
        if gold.contains_matrix_op() && !matches!(gold, Expr::Matrix { .. }) {
            g_owned = Some(simplify_basic(gold.clone(), &cfg.budget));
        }
        if pred.contains_matrix_op() && !matches!(pred, Expr::Matrix { .. }) {
            p_owned = Some(simplify_basic(pred.clone(), &cfg.budget));
        }
    }
    let gold = g_owned.as_ref().unwrap_or(gold);
    let pred = p_owned.as_ref().unwrap_or(pred);
    if matches!(gold, Expr::Matrix { .. }) || matches!(pred, Expr::Matrix { .. }) {
        return compare_matrices(gold, pred, cfg, d, eb);
    }
    if matches!(gold, Expr::Piecewise(_)) || matches!(pred, Expr::Piecewise(_)) {
        return compare_piecewise(gold, pred, cfg, d, eb);
    }

    // 9. Indefinite integral equivalence
    if let Some(ok) = compare_indefinite_integral(gold, pred, cfg, d, eb) {
        return ok;
    }

    // 10. Symbols
    if matches!(gold, Expr::Symbol(_)) || matches!(pred, Expr::Symbol(_)) {
        if compare_symbols(gold, pred) {
            return true;
        }
        if matches!(gold, Expr::Symbol(_)) && matches!(pred, Expr::Symbol(_)) {
            return false;
        }
    }

    // 11. Percentage / numeric / exact / multi-point probing equivalence
    compare_numeric_or_algebraic(gold, pred, cfg, d, eb)
}

/// Check that a non-assignment equation is NOT a proven contradiction (`0 = 42`, `x - x = 1`,
/// `1/0 = 42`, `sqrt(-1) = 2`) and NEVER fails open on budget exhaustion!
fn equation_is_consistent(expr: &Expr, cfg: &VerifyConfig, d: usize, eb: &mut EvalBudget) -> bool {
    if eb.steps_left == 0 || eb.is_timed_out() {
        return false;
    }
    match expr {
        Expr::Relation {
            op: RelOp::Eq,
            lhs,
            rhs,
        } => {
            // Only skip consistency probing for genuine user undefined functions (`f(x)`),
            // NOT synthetic subscript nodes (`__sub_x` from `x_{mn}`)!
            if lhs
                .undefined_func_names()
                .iter()
                .any(|n| !n.starts_with("__sub_"))
            {
                return true;
            }
            if matches!(lhs.as_ref(), Expr::Symbol(s) if s == "e") {
                return expr_eq_inner(&Expr::Const(MathConst::E), rhs, cfg, d, false, eb);
            }
            let lhs_free = lhs.free_symbols();
            if !lhs_free.is_empty() {
                // Reject provably impossible constant-LHS symbolic contradictions like `x - x = 1`!
                let mut e1 = HashMap::with_capacity(lhs_free.len());
                let mut e2 = HashMap::with_capacity(lhs_free.len());
                for (idx, v) in lhs_free.iter().enumerate() {
                    e1.insert(v.clone(), sample_independent_real(0, idx, true));
                    e2.insert(v.clone(), sample_independent_real(7, idx, true));
                }
                if let (Some(v1), Some(v2), Some(vr)) = (
                    eval_real_budgeted(lhs, &e1, 0, cfg.budget.max_depth, eb),
                    eval_real_budgeted(lhs, &e2, 0, cfg.budget.max_depth, eb),
                    eval_real_const_budgeted(rhs, cfg.budget.max_depth, eb),
                ) {
                    // LHS evaluates to the same constant at two independent points, yet disagrees with RHS
                    if approx_real_eq(v1, v2, 10) && !approx_real_eq(v1, vr, 8) {
                        return false;
                    }
                }
                if eb.steps_left == 0 || eb.is_timed_out() {
                    return false;
                }
                return true;
            }
            let lhs_s = simplify_basic((**lhs).clone(), &cfg.budget);
            let rhs_s = simplify_basic((**rhs).clone(), &cfg.budget);
            if lhs_s.contains_nan_or_zoo()
                || rhs_s.contains_nan_or_zoo()
                || has_explicit_undefined_op(&lhs_s)
                || has_explicit_undefined_op(&rhs_s)
            {
                return false;
            }
            if expr_eq_inner(&lhs_s, &rhs_s, cfg, d, false, eb) {
                return true;
            }
            if eb.steps_left == 0 || eb.is_timed_out() {
                return false;
            }
            // Reject if both sides concretely evaluate (exact rational, finite real, OR finite complex) and disagree!
            if eval_exact_rational(&lhs_s, &cfg.budget, 0).is_some()
                && eval_exact_rational(&rhs_s, &cfg.budget, 0).is_some()
            {
                return false;
            }
            if eval_real_const_budgeted(&lhs_s, cfg.budget.max_depth, eb).is_some()
                && eval_real_const_budgeted(&rhs_s, cfg.budget.max_depth, eb).is_some()
            {
                return false;
            }
            let empty_c = HashMap::new();
            if eval_complex_budgeted(&lhs_s, &empty_c, 0, cfg.budget.max_depth, eb).is_some()
                && eval_complex_budgeted(&rhs_s, &empty_c, 0, cfg.budget.max_depth, eb).is_some()
            {
                return false;
            }
            if eb.steps_left == 0 || eb.is_timed_out() {
                return false;
            }
            // Fail closed on unverified huge constant equations (`2^4096 = 1` vs `1`!)
            false
        }
        Expr::And(items) => items.iter().all(|it| equation_is_consistent(it, cfg, d, eb)),
        _ => false,
    }
}

/// Centralized validation for assignment relations & chains across gold, pred, and finite-set elements:
/// - rejects extra dropped symbolic constraints on BOTH sides (`And(x=y, y=2)` vs `x=2`)
/// - rejects self-contradictory first steps (`x = x + 1`, `And(x = x + 1, x + 1 = 0)`)
/// - rejects impossible `|x| = negative` on gold, pred, AND `{|x| = -1}`!
fn validate_assignment_chain(
    expr: &Expr,
    other_free: &std::collections::BTreeSet<String>,
    is_other_eq: bool,
    cfg: &VerifyConfig,
    d: usize,
    eb: &mut EvalBudget,
) -> bool {
    if eb.steps_left == 0 || eb.is_timed_out() {
        return false;
    }
    // Check self-contradictory first equation (`x = x + 1` -> `lhs - rhs = -1 != 0`)
    if let Some((flhs, frhs, _)) = relation_lhs_rhs(take_first_relation(expr)) {
        let lfree = flhs.free_symbols();
        let rfree = frhs.free_symbols();
        if !lfree.is_empty() && lfree.iter().any(|s| rfree.contains(s)) {
            let diff = simplify_basic(
                Expr::Add(vec![flhs.clone(), Expr::Neg(Box::new(frhs.clone()))]),
                &cfg.budget,
            );
            if diff.free_symbols().is_empty()
                && !diff.contains_nan_or_zoo()
                && !expr_eq_inner(&diff, &Expr::zero(), cfg, d, false, eb)
            {
                return false;
            }
        }
        // Reject impossible `|x| = negative`
        if matches!(flhs, Expr::Func { kind: FuncKind::Abs, .. }) {
            if let Some((_, lrhs, _)) = relation_lhs_rhs(take_last_relation(expr)) {
                if let Some(rv) = eval_real_const_budgeted(lrhs, cfg.budget.max_depth, eb) {
                    if rv < 0.0 {
                        return false;
                    }
                }
            }
        }
    }
    if let Expr::And(items) = expr {
        if items.len() >= 2 {
            let extra_sym = is_other_eq
                && items[1..].iter().any(|it| {
                    relation_lhs_rhs(it).is_some_and(|(l, _, _)| {
                        l.free_symbols().iter().any(|s| !other_free.contains(s))
                    })
                });
            if extra_sym {
                return false;
            }
            if !items[1..]
                .iter()
                .all(|it| equation_is_consistent(it, cfg, d, eb))
            {
                return false;
            }
        }
    }
    true
}

fn is_case_sensitive_greek(s: &str) -> bool {
    matches!(
        s,
        "Gamma"
            | "gamma"
            | "Delta"
            | "delta"
            | "Theta"
            | "theta"
            | "Lambda"
            | "lambda"
            | "Xi"
            | "xi"
            | "Pi"
            | "pi"
            | "Sigma"
            | "sigma"
            | "Upsilon"
            | "upsilon"
            | "Phi"
            | "phi"
            | "Psi"
            | "psi"
            | "Omega"
            | "omega"
    )
}

fn is_known_text_word(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "odd"
            | "even"
            | "yes"
            | "no"
            | "true"
            | "false"
            | "none"
            | "all"
            | "both"
            | "neither"
            | "never"
            | "always"
            | "sometimes"
            | "infinite"
            | "infinity"
            | "undefined"
            | "diverges"
            | "converges"
            | "linear"
            | "quadratic"
            | "constant"
            | "positive"
            | "negative"
            | "zero"
            | "prime"
            | "composite"
            | "real"
            | "imaginary"
            | "rational"
            | "irrational"
    )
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

    // Handle known English text word `\text{odd}` vs bare `odd` (parsed as `o*d*d`),
    // without falsely equating arbitrary anagrams like `\text{abc}` == `bca`! (P1-06)
    if let (Expr::Symbol(s), Expr::Mul(factors)) | (Expr::Mul(factors), Expr::Symbol(s)) =
        (gold, pred)
    {
        if is_known_text_word(s) {
            let mut concat = String::new();
            let mut all_sym = true;
            for f in factors {
                match f {
                    Expr::Symbol(ch) if ch.len() == 1 => concat.push_str(ch),
                    Expr::Const(MathConst::E) => concat.push('e'),
                    Expr::Const(MathConst::I) => concat.push('i'),
                    _ => {
                        all_sym = false;
                        break;
                    }
                }
            }
            if all_sym {
                let mut a: Vec<char> = s.to_lowercase().chars().collect();
                let mut b: Vec<char> = concat.to_lowercase().chars().collect();
                a.sort_unstable();
                b.sort_unstable();
                return a == b;
            }
        }
    }

    if let (Expr::Symbol(g), Expr::Symbol(p)) = (gold, pred) {
        if g == p {
            return true;
        }
        // Only case-fold pure ASCII English words (not `x_1`/`X_1` and not Greek `\Delta`/`\delta`! P1-06)
        let g_word = g.len() > 1
            && g.chars().all(|c| c.is_ascii_alphabetic())
            && !is_case_sensitive_greek(g);
        let p_word = p.len() > 1
            && p.chars().all(|c| c.is_ascii_alphabetic())
            && !is_case_sensitive_greek(p);
        if g_word && p_word {
            return g.eq_ignore_ascii_case(p);
        }
    }

    false
}

/// Compare Piecewise functions positionally unless branch conditions are proven pairwise disjoint (P1-16).
fn compare_piecewise(
    gold: &Expr,
    pred: &Expr,
    cfg: &VerifyConfig,
    d: usize,
    eb: &mut EvalBudget,
) -> bool {
    let (Expr::Piecewise(gb), Expr::Piecewise(pb)) = (gold, pred) else {
        return false;
    };
    if gb.len() != pb.len() {
        return false;
    }
    let g_conds: Vec<Option<&Expr>> = gb.iter().map(|(_, c)| c.as_ref()).collect();
    let p_conds: Vec<Option<&Expr>> = pb.iter().map(|(_, c)| c.as_ref()).collect();
    if conditions_pairwise_disjoint(&g_conds, &cfg.budget, eb)
        && conditions_pairwise_disjoint(&p_conds, &cfg.budget, eb)
    {
        let mut used = vec![false; pb.len()];
        for (gv, gc) in gb {
            let mut matched = false;
            for (j, (pv, pc)) in pb.iter().enumerate() {
                if used[j] {
                    continue;
                }
                let cond_ok = match (gc, pc) {
                    (None, None) => true,
                    (Some(a), Some(b)) => expr_eq_inner(a, b, cfg, d, false, eb),
                    _ => false,
                };
                if cond_ok && expr_eq_inner(gv, pv, cfg, d, false, eb) {
                    used[j] = true;
                    matched = true;
                    break;
                }
            }
            if !matched {
                return false;
            }
        }
        return true;
    }

    // Overlapping or unproven-disjoint branches: strict first-match positional comparison!
    gb.iter().zip(pb.iter()).all(|((gv, gc), (pv, pc))| {
        let cond_ok = match (gc, pc) {
            (None, None) => true,
            (Some(a), Some(b)) => expr_eq_inner(a, b, cfg, d, false, eb),
            _ => false,
        };
        cond_ok && expr_eq_inner(gv, pv, cfg, d, false, eb)
    })
}

/// Check equivalence when one side is an indefinite integral `\int f(x) dx` and the other is an
/// antiderivative `F(x)` (optionally `+ C`): verifies `d/dx F(x) == f(x)` via exact dual-number probing!
fn compare_indefinite_integral(
    gold: &Expr,
    pred: &Expr,
    cfg: &VerifyConfig,
    d: usize,
    eb: &mut EvalBudget,
) -> Option<bool> {
    let check_pair = |integ: &Expr, antideriv: &Expr, eb: &mut EvalBudget| -> Option<bool> {
        let Expr::Integral {
            var,
            lower: None,
            upper: None,
            body,
        } = integ
        else {
            return None;
        };
        let vname = Expr::resolved_integral_var(var, body)?;
        // Reject discontinuous step functions that actually depend on `vname` (e.g. `x^2 + floor(x)`),
        // while allowing constant step terms like `x + floor(pi)`!
        if antideriv.contains_discontinuous_step_of(&vname) {
            return Some(false);
        }
        // Differentiate the candidate antiderivative with respect to `vname`!
        // Any additive integration constant `+ C` automatically vanishes under `d/d(vname)`!
        let deriv = Expr::Derivative {
            var: vname,
            order: 1,
            body: Box::new(antideriv.clone()),
        };
        Some(expr_eq_inner(body, &deriv, cfg, d, false, eb))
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
        let rv1 = Expr::resolved_integral_var(v1, b1);
        let rv2 = Expr::resolved_integral_var(v2, b2);
        if v1 == v2 || (rv1.is_some() && rv1 == rv2) {
            return Some(expr_eq_inner(b1, b2, cfg, d, false, eb));
        }
        if !cfg.strict {
            if let (Some(var1), Some(var2)) = (rv1, rv2) {
                let mut fresh = "__int_var".to_string();
                let f1 = b1.free_symbols();
                let f2 = b2.free_symbols();
                while f1.contains(&fresh) || f2.contains(&fresh) {
                    fresh.push('_');
                }
                let mut m1 = HashMap::new();
                m1.insert(var1, fresh.clone());
                let mut m2 = HashMap::new();
                m2.insert(var2, fresh);
                let nb1 = b1.substitute_symbols(&m1);
                let nb2 = b2.substitute_symbols(&m2);
                return Some(expr_eq_inner(&nb1, &nb2, cfg, d, false, eb));
            }
        }
    }
    if let Some(res) = check_pair(gold, pred, eb) {
        return Some(res);
    }
    if let Some(res) = check_pair(pred, gold, eb) {
        return Some(res);
    }
    None
}

fn compare_matrices(
    gold: &Expr,
    pred: &Expr,
    cfg: &VerifyConfig,
    d: usize,
    eb: &mut EvalBudget,
) -> bool {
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
                .all(|(a, b)| expr_eq_inner(a, b, cfg, d, false, eb))
        }
        _ => false,
    }
}

fn extract_eq_chain_members(expr: &Expr) -> Option<Vec<Expr>> {
    let Expr::And(items) = expr else {
        return None;
    };
    if items.len() < 2 {
        return None;
    }
    let mut members = Vec::with_capacity(items.len() + 1);
    for (idx, item) in items.iter().enumerate() {
        let Expr::Relation {
            op: RelOp::Eq,
            lhs,
            rhs,
        } = item
        else {
            return None;
        };
        if idx == 0 {
            members.push((**lhs).clone());
        } else if members.last() != Some(lhs.as_ref()) {
            // Disconnected system of equations like `And(x = 1, y = 2)` is NOT an equality chain!
            return None;
        }
        members.push((**rhs).clone());
    }
    Some(members)
}

/// Expand `|e| < c`, `|e| <= c`, `c > |e|`, `c >= |e|` into chained `And([-c < e, e < c])` (upstream PR #99).
fn expand_abs_inequality(expr: &Expr, budget: &crate::config::BudgetConfig) -> Option<Expr> {
    let Expr::Relation { op, lhs, rhs } = expr else {
        return None;
    };
    let (inner, bound, norm_op) = match (op, lhs.as_ref(), rhs.as_ref()) {
        (
            RelOp::Lt | RelOp::Le,
            Expr::Func {
                kind: FuncKind::Abs,
                args,
            },
            b,
        ) if args.len() == 1 => (&args[0], b, *op),
        (
            RelOp::Gt | RelOp::Ge,
            b,
            Expr::Func {
                kind: FuncKind::Abs,
                args,
            },
        ) if args.len() == 1 => (&args[0], b, op.flip()),
        _ => return None,
    };
    let neg_bound = simplify_basic(Expr::Neg(Box::new(bound.clone())), budget);
    Some(Expr::And(vec![
        Expr::Relation {
            op: norm_op,
            lhs: Box::new(neg_bound),
            rhs: Box::new(inner.clone()),
        },
        Expr::Relation {
            op: norm_op,
            lhs: Box::new(inner.clone()),
            rhs: Box::new(bound.clone()),
        },
    ]))
}

fn compare_relations(
    gold: &Expr,
    pred: &Expr,
    cfg: &VerifyConfig,
    d: usize,
    eb: &mut EvalBudget,
) -> bool {
    if let (Expr::And(gv), Expr::And(pv)) = (gold, pred) {
        // For large univariate conjunctions (e.g. >16 terms), try O(n) exact interval solving FIRST
        // to avoid O(n^2) pairwise matching overhead and strictly honor the shared EvalBudget!
        if gv.len() > 16 || pv.len() > 16 {
            let g_vars = gold.free_symbols();
            if g_vars.len() == 1
                && g_vars == pred.free_symbols()
                && gold.undefined_func_apps() == pred.undefined_func_apps()
            {
                if let (Some(gs), Some(ps)) = (
                    relation_to_set_budgeted(gold, &cfg.budget, eb),
                    relation_to_set_budgeted(pred, &cfg.budget, eb),
                ) {
                    return compare_sets_and_tuples(&gs, &ps, cfg, d, eb);
                }
            }
        }
        if gv.len() == pv.len() {
            // Order-independent 1-to-1 matching (`1 < x < 3` vs `3 > x > 1`, upstream PR #97)
            let mut used = vec![false; pv.len()];
            let mut all_matched = true;
            for g in gv {
                if !eb.tick() {
                    return false;
                }
                let mut matched = false;
                for (j, p) in pv.iter().enumerate() {
                    if !eb.tick() {
                        return false;
                    }
                    if !used[j] && compare_relations(g, p, cfg, d, eb) {
                        used[j] = true;
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    all_matched = false;
                    break;
                }
            }
            if all_matched {
                return true;
            }
        }
        // Fall through to univariate relation-to-set fallback (handles redundant bounds like `x>0 & x<2 & x<3`)
    }

    // Handle `|e| < c` vs `-c < e < c` (and flipped `c > |e|`, upstream PR #99)
    if matches!(gold, Expr::And(_)) && matches!(pred, Expr::Relation { .. }) {
        if let Some(expanded) = expand_abs_inequality(pred, &cfg.budget) {
            if compare_relations(gold, &expanded, cfg, d, eb) {
                return true;
            }
        }
    }
    if matches!(pred, Expr::And(_)) && matches!(gold, Expr::Relation { .. }) {
        if let Some(expanded) = expand_abs_inequality(gold, &cfg.budget) {
            if compare_relations(&expanded, pred, cfg, d, eb) {
                return true;
            }
        }
    }

    // Univariate relation-to-set fallback when both sides share the exact same single variable
    // AND identical undefined-function applications (`0 < f(x) < 1` != `0 < g(x) < 1`!).
    if matches!(gold, Expr::And(_)) || matches!(pred, Expr::And(_)) {
        let g_vars = gold.free_symbols();
        if g_vars.len() == 1
            && g_vars == pred.free_symbols()
            && gold.undefined_func_apps() == pred.undefined_func_apps()
        {
            if let (Some(gs), Some(ps)) = (
                relation_to_set_budgeted(gold, &cfg.budget, eb),
                relation_to_set_budgeted(pred, &cfg.budget, eb),
            ) {
                if compare_sets_and_tuples(&gs, &ps, cfg, d, eb) {
                    return true;
                }
            }
        }
        return false;
    }

    let (Some((gl, gr, gop)), Some((pl, pr, pop))) =
        (relation_lhs_rhs(gold), relation_lhs_rhs(pred))
    else {
        return false;
    };

    // Exact univariate affine / absolute-value solution-set comparison FIRST when both sides are
    // over the same single variable and identical undefined-function applications:
    // decisive for `x = 10^{10}` vs `x + 1 = 10^{10}` (False) AND `x > 0` vs `x / 10^{13} > 0` (True)!
    {
        let g_vars = gold.free_symbols();
        if g_vars.len() == 1
            && g_vars == pred.free_symbols()
            && gold.undefined_func_apps() == pred.undefined_func_apps()
            && !contains_complex_only_op(gold)
            && !contains_complex_only_op(pred)
        {
            if let (Some(gs), Some(ps)) = (
                relation_to_set_budgeted(gold, &cfg.budget, eb),
                relation_to_set_budgeted(pred, &cfg.budget, eb),
            ) {
                return compare_sets_and_tuples(&gs, &ps, cfg, d, eb);
            }
        }
    }

    // Direct match on both sides (fast path for `f(y) = y`, `F_n = \sum...`).
    // Also detect exact nonzero constant shift on shared RHS (`x^2 = 10^10` vs `x^2 + 1 = 10^10`!)
    if gop == pop {
        let lhs_same = expr_eq_inner(gl, pl, cfg, d, false, eb);
        let rhs_same = expr_eq_inner(gr, pr, cfg, d, false, eb);
        if lhs_same && rhs_same {
            return true;
        }
        if lhs_same && !rhs_same && gl == pl && gr.free_symbols().is_empty() && pr.free_symbols().is_empty() {
            return false;
        }
        if rhs_same && !lhs_same && gr == pr {
            if gl.free_symbols().is_empty() && pl.free_symbols().is_empty() {
                return false;
            }
            // If `gl - pl` simplifies to a nonzero constant (e.g. `x^2 - (x^2 + 1) = -1`),
            // then `gl = c` and `pl = c` differ by a constant shift and cannot share roots!
            let shift = simplify_basic(
                Expr::Add(vec![gl.clone(), Expr::Neg(Box::new(pl.clone()))]),
                &cfg.budget,
            );
            if shift.free_symbols().is_empty()
                && !expr_eq_inner(&shift, &Expr::zero(), cfg, d, false, eb)
            {
                return false;
            }
        }
    }
    if gop.flip() == pop
        && expr_eq_inner(gl, pr, cfg, d, false, eb)
        && expr_eq_inner(gr, pl, cfg, d, false, eb)
    {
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

    // Exact zero-vs-nonzero check on constant decimal/rational residuals (`1=1` != `0=Float(1e-13)`!)
    if g_diff.free_symbols().is_empty() && p_diff.free_symbols().is_empty() {
        if let (Some(rg), Some(rp)) = (
            expr_to_exact_or_decimal_rational(&g_diff, cfg),
            expr_to_exact_or_decimal_rational(&p_diff, cfg),
        ) {
            let zero = BigRational::from_integer(0.into());
            if (rg == zero) != (rp == zero) {
                return false;
            }
        }
    }

    if gop == pop {
        if !g_diff.free_symbols().is_empty() && g_diff.free_symbols() == p_diff.free_symbols() {
            let shift = simplify_basic(
                Expr::Add(vec![g_diff.clone(), Expr::Neg(Box::new(p_diff.clone()))]),
                &cfg.budget,
            );
            if shift.free_symbols().is_empty() && !shift.contains_nan_or_zoo() {
                if let Some(r) = eval_exact_rational(&shift, &cfg.budget, 0) {
                    if !r.is_zero() {
                        return false;
                    }
                }
            }
        }
        if expr_eq_inner(&g_diff, &p_diff, cfg, d, false, eb) {
            return true;
        }
        let require_positive = !matches!(gop, RelOp::Eq | RelOp::Ne);
        if are_proportional(&g_diff, &p_diff, require_positive, cfg, eb) {
            return true;
        }
    }

    if gop.flip() == pop {
        let neg_p_diff = simplify_basic(Expr::Neg(Box::new(p_diff.clone())), &cfg.budget);
        if expr_eq_inner(&g_diff, &neg_p_diff, cfg, d, false, eb) {
            return true;
        }
        let require_positive = !matches!(gop, RelOp::Eq | RelOp::Ne);
        if are_proportional(&g_diff, &neg_p_diff, require_positive, cfg, eb) {
            return true;
        }
    }

    // For two equations `gl = gr` and `pl = pr`, check univariate relation_to_set equivalence
    // ONLY when both equations reference the same variable(s) AND identical undefined function applications
    if gop == RelOp::Eq
        && pop == RelOp::Eq
        && gold.free_symbols() == pred.free_symbols()
        && gold.undefined_func_apps() == pred.undefined_func_apps()
    {
        if let (Some(gs), Some(ps)) = (
            relation_to_set_budgeted(gold, &cfg.budget, eb),
            relation_to_set_budgeted(pred, &cfg.budget, eb),
        ) {
            if compare_sets_and_tuples(&gs, &ps, cfg, d, eb) {
                return true;
            }
        }
    }

    false
}

/// Deterministic SplitMix64 mixing so every `(sample, var)` pair gets an algebraically independent
/// pseudorandom value in `[0, 1)` (eliminates affine dependencies like `x + z == 2y`, P0-01).
#[inline]
fn splitmix64_unit(mut x: u64) -> f64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Top 53 bits -> uniform in [0, 1)
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn sample_independent_real(sample_idx: usize, var_idx: usize, signed: bool) -> f64 {
    let seed = ((sample_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03))
        ^ ((var_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ 0x243F_6A88_85A3_08D3;
    let u = splitmix64_unit(seed);
    // Span multiple magnitude scales: moderate [0.35, 4.5] AND wider [5.5, 16.0] so piecewise/abs/floor
    // shifts like `|x+5|-5`, `max(0, x-5)`, and `floor(|x|/5)` are reliably caught without overflowing `e^{3x}`!
    let mag = if sample_idx < 6 || sample_idx == 8 || sample_idx == 9 {
        0.35 + 4.15 * u
    } else {
        5.5 + 10.5 * u
    };
    if signed {
        let sign_seed = seed.wrapping_add(0x517C_C1B7_2722_0A95);
        // Guarantee positive, negative, AND mixed-sign probes even when only 8 samples run!
        if sample_idx < 3 {
            mag
        } else if sample_idx < 5 {
            -mag
        } else if splitmix64_unit(sign_seed) < 0.5 {
            -mag
        } else {
            mag
        }
    } else {
        mag
    }
}

/// Test whether `a(x) == k * b(x)` for a constant scalar `k != 0` (and `k > 0` if `require_positive`)
/// across independent positive and negative probe points with scale-invariant relative tolerance.
fn are_proportional(
    a: &Expr,
    b: &Expr,
    require_positive: bool,
    cfg: &VerifyConfig,
    eb: &mut EvalBudget,
) -> bool {
    // Never run real-only proportionality when either side contains complex-only ops (`x = 0` != `Re(x) = 0`!)
    // or differing undefined-function applications (`f(0) = 10` != `f(1) = 20`!)
    if contains_complex_only_op(a)
        || contains_complex_only_op(b)
        || a.undefined_func_apps() != b.undefined_func_apps()
    {
        return false;
    }
    let mut vars = a.free_symbols();
    vars.extend(b.free_symbols());
    let var_list: Vec<String> = vars.into_iter().collect();

    if var_list.is_empty() {
        // Exact decimal/rational zero-vs-nonzero check first (`1 = 1` != `0 = 1e-13`!)
        if let (Some(ra), Some(rb)) = (
            expr_to_exact_or_decimal_rational(a, cfg),
            expr_to_exact_or_decimal_rational(b, cfg),
        ) {
            let zero = BigRational::from_integer(0.into());
            let za = ra == zero;
            let zb = rb == zero;
            if za && zb {
                return true;
            }
            if za != zb {
                return false;
            }
            let k = ra / rb;
            return !require_positive || k > zero;
        }
        let (Some(va), Some(vb)) = (
            eval_real_const_budgeted(a, cfg.budget.max_depth, eb),
            eval_real_const_budgeted(b, cfg.budget.max_depth, eb),
        ) else {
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
    let mut domain_mismatch = 0usize;

    for sample_idx in 0..12usize {
        if !eb.tick() {
            return false;
        }
        let mut env = HashMap::with_capacity(var_list.len());
        for (v_idx, vname) in var_list.iter().enumerate() {
            env.insert(vname.clone(), sample_independent_real(sample_idx, v_idx, true));
        }
        match (
            eval_real_budgeted(a, &env, 0, cfg.budget.max_depth, eb),
            eval_real_budgeted(b, &env, 0, cfg.budget.max_depth, eb),
        ) {
            (Some(va), Some(vb)) => {
                if va.abs() < 1e-12 && vb.abs() < 1e-12 {
                    continue;
                }
                if vb.abs() < 1e-12 {
                    return false;
                }
                let k = va / vb;
                if !k.is_finite() || k == 0.0 || (require_positive && k <= 0.0) {
                    return false;
                }
                match ratio {
                    None => ratio = Some(k),
                    Some(prev) => {
                        // Scale-invariant relative tolerance (fixes P0-04: `x = 1` vs `1e10*x = 0`!)
                        if (k - prev).abs() > 1e-8 * prev.abs().max(k.abs()) {
                            return false;
                        }
                    }
                }
                valid += 1;
            }
            (Some(_), None) | (None, Some(_)) => {
                domain_mismatch += 1;
                if domain_mismatch >= 2 {
                    return false;
                }
            }
            (None, None) => {}
        }
    }

    valid >= 4 && domain_mismatch == 0
}

fn compare_sets_and_tuples(
    gold: &Expr,
    pred: &Expr,
    cfg: &VerifyConfig,
    d: usize,
    eb: &mut EvalBudget,
) -> bool {
    // Wrap non-set/non-tuple into singleton FiniteSet (matching grader.py::sympy_compare_sets),
    // and canonicalize real interval unions / closed singletons (`[0, 1] U [1, 2]` -> `[0, 2]`, `[1, 1]` -> `{1}`).
    let a_raw = if gold.is_set_or_tuple() {
        gold.clone()
    } else {
        Expr::FiniteSet(vec![gold.clone()])
    };
    let b_raw = if pred.is_set_or_tuple() {
        pred.clone()
    } else {
        Expr::FiniteSet(vec![pred.clone()])
    };
    let a_norm = normalize_interval_set_budgeted(&a_raw, &cfg.budget, eb).unwrap_or(a_raw);
    let b_norm = normalize_interval_set_budgeted(&b_raw, &cfg.budget, eb).unwrap_or(b_raw);
    let a_set = match a_norm {
        Expr::FiniteSet(v) if v.is_empty() => Expr::EmptySet,
        other => other,
    };
    let b_set = match b_norm {
        Expr::FiniteSet(v) if v.is_empty() => Expr::EmptySet,
        other => other,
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
        ) => {
            // Expand `%` to exact `/100` inside interval boundaries so `x <= 28%` != `x <= 28`!
            let expand_pct = |e: &Expr| -> Expr {
                match e {
                    Expr::Percent(inner) => Expr::Div(inner.clone(), Box::new(Expr::int(100))),
                    other => other.clone(),
                }
            };
            lo1 == lo2
                && ro1 == ro2
                && expr_eq_inner(&expand_pct(s1), &expand_pct(s2), cfg, d, false, eb)
                && expr_eq_inner(&expand_pct(e1), &expand_pct(e2), cfg, d, false, eb)
        }

        (Expr::Union(u1), Expr::Union(u2)) => {
            let flat1 = flatten_union(u1);
            let flat2 = flatten_union(u2);
            compare_unordered_list(&flat1, &flat2, cfg, d, eb)
        }

        (Expr::Intersection(i1), Expr::Intersection(i2)) => {
            compare_unordered_list(i1, i2, cfg, d, eb)
        }

        (Expr::SetDiff(a1, b1), Expr::SetDiff(a2, b2)) => {
            expr_eq_inner(a1, a2, cfg, d, false, eb) && expr_eq_inner(b1, b2, cfg, d, false, eb)
        }

        // Tuple vs Tuple: strict positional order
        (Expr::Tuple(t1), Expr::Tuple(t2)) => {
            t1.len() == t2.len()
                && t1
                    .iter()
                    .zip(t2.iter())
                    .all(|(x, y)| expr_eq_inner(x, y, cfg, d, false, eb))
        }

        // FiniteSet vs FiniteSet: order-independent matching (with deduplication & assignment unwrapping!)
        (Expr::FiniteSet(s1), Expr::FiniteSet(s2)) => {
            let u1 = dedup_elements(s1, cfg, d, eb);
            let u2 = dedup_elements(s2, cfg, d, eb);
            if compare_unordered_list(&u1, &u2, cfg, d, eb) {
                return true;
            }
            // Handle `AB=4, CD=5` vs `4, 5` or `a=4, -8, -10` vs `-10, -8, 4`
            // ONLY unwrap elements whose chains are consistent (rejects `{x = 1 = 2}` vs `{2}`!)
            let unwrapped1: Vec<Expr> = u1
                .iter()
                .map(|e| unwrap_eq_elem_checked(e, cfg, d, eb))
                .collect();
            let unwrapped2: Vec<Expr> = u2
                .iter()
                .map(|e| unwrap_eq_elem_checked(e, cfg, d, eb))
                .collect();
            let both_all_assign = u1.iter().all(|e| e.is_assignment_relation())
                && u2.iter().all(|e| e.is_assignment_relation());
            if !both_all_assign && compare_unordered_list(&unwrapped1, &unwrapped2, cfg, d, eb) {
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
                    .all(|(x, y)| expr_eq_inner(x, y, cfg, d, false, eb))
        }

        (Expr::FiniteSet(s1), Expr::Tuple(t2)) => {
            s1.len() == t2.len()
                && s1
                    .iter()
                    .zip(t2.iter())
                    .all(|(x, y)| expr_eq_inner(x, y, cfg, d, false, eb))
        }

        // Open Interval(a, b) vs 2-element Tuple ONLY (ambiguous `(1, 3)` pair notation),
        // NEVER vs FiniteSet `{0, 1}`! (Fixes P1-04: `0 < x < 1` vs `{0, 1}` -> False)
        (
            Expr::Interval {
                start,
                end,
                left_open: true,
                right_open: true,
            },
            Expr::Tuple(elems),
        ) if elems.len() == 2 => {
            let pair = Expr::Tuple(vec![(**start).clone(), (**end).clone()]);
            compare_sets_and_tuples(&pair, &b_set, cfg, d, eb)
        }

        (
            Expr::Tuple(elems),
            Expr::Interval {
                start,
                end,
                left_open: true,
                right_open: true,
            },
        ) if elems.len() == 2 => {
            let pair = Expr::Tuple(vec![(**start).clone(), (**end).clone()]);
            compare_sets_and_tuples(&a_set, &pair, cfg, d, eb)
        }

        _ => false,
    }
}

fn unwrap_eq_elem_checked(
    e: &Expr,
    cfg: &VerifyConfig,
    d: usize,
    eb: &mut EvalBudget,
) -> Expr {
    if e.is_assignment_relation() {
        let empty = std::collections::BTreeSet::new();
        if validate_assignment_chain(e, &empty, false, cfg, d, eb) {
            if let Some((_, rhs, _)) = relation_lhs_rhs(take_last_relation(e)) {
                return rhs.clone();
            }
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

fn dedup_elements(items: &[Expr], cfg: &VerifyConfig, d: usize, eb: &mut EvalBudget) -> Vec<Expr> {
    let mut unique: Vec<Expr> = Vec::with_capacity(items.len());
    for item in items {
        if !eb.tick() {
            return items.to_vec();
        }
        let mut dup = false;
        for u in &unique {
            if !eb.tick() {
                return items.to_vec();
            }
            if expr_eq_inner(u, item, cfg, d, false, eb) {
                dup = true;
                break;
            }
        }
        if !dup {
            unique.push(item.clone());
        }
    }
    unique
}

/// Order-independent 1-to-1 matching for small/medium sets.
fn compare_unordered_list(
    a: &[Expr],
    b: &[Expr],
    cfg: &VerifyConfig,
    d: usize,
    eb: &mut EvalBudget,
) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut used = vec![false; b.len()];
    for x in a {
        if !eb.tick() {
            return false;
        }
        let mut matched = false;
        for (j, y) in b.iter().enumerate() {
            if !eb.tick() {
                return false;
            }
            if !used[j] && expr_eq_inner(x, y, cfg, d, false, eb) {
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

fn compare_numeric_or_algebraic(
    gold: &Expr,
    pred: &Expr,
    cfg: &VerifyConfig,
    _d: usize,
    eb: &mut EvalBudget,
) -> bool {
    // 1. Atomic number / percentage rules:
    //    - `28% == 28` -> True (upstream compat) AND `100% == 1` -> True (exact value, P1-10!)
    //    - `28% == 0.28` -> True
    //    - `28/100 == 28` -> False
    //    - `1/3 == 0.333` -> True at float_rounding=3, False at float_rounding=4
    //    - `1000000000000.0 == 1000000000001` -> False (exact decimal quantization, P1-11!)
    if is_atomic_number(gold) || is_atomic_number(pred) {
        if (is_atomic_float(gold) || is_atomic_float(pred))
            && gold.free_symbols().is_empty()
            && pred.free_symbols().is_empty()
        {
            // Prefer exact rational decimal quantization when both sides are exact/decimal rationals (P1-11)
            if let (Some(ra), Some(rb)) = (
                expr_to_exact_or_decimal_rational(gold, cfg),
                expr_to_exact_or_decimal_rational(pred, cfg),
            ) {
                if ra == rb {
                    return true;
                }
                if let (Some(qa), Some(qb)) = (
                    round_rational_to_places(&ra, cfg.float_rounding),
                    round_rational_to_places(&rb, cfg.float_rounding),
                ) {
                    return qa == qb;
                }
            }
            if let (Some(ga), Some(pb)) = (
                eval_real_const_budgeted(gold, cfg.budget.max_depth, eb),
                eval_real_const_budgeted(pred, cfg.budget.max_depth, eb),
            ) {
                if float_rounded_eq(ga, pb, cfg.float_rounding) {
                    return true;
                }
                return false;
            }
            // Fall back to complex constant evaluation for `Float(1.0)` vs `i * (-i)`!
            let empty_c = HashMap::new();
            if let (Some(gc), Some(pc)) = (
                eval_complex_budgeted(gold, &empty_c, 0, cfg.budget.max_depth, eb),
                eval_complex_budgeted(pred, &empty_c, 0, cfg.budget.max_depth, eb),
            ) {
                if gc.im.abs() <= 1e-9 && pc.im.abs() <= 1e-9 {
                    return float_rounded_eq(gc.re, pc.re, cfg.float_rounding);
                }
            }
            return false;
        }

        if is_atomic_int(gold) && is_atomic_int(pred) {
            let (gi, gp) = unwrap_pct(gold);
            let (pi, pp) = unwrap_pct(pred);
            if gi == pi {
                return true;
            }
            // Also check true mathematical value when one side is a percent (`100% == 1`, P1-10)
            if gp != pp {
                if let (Some(ra), Some(rb)) = (
                    eval_exact_rational(gold, &cfg.budget, 0),
                    eval_exact_rational(pred, &cfg.budget, 0),
                ) {
                    return ra == rb;
                }
            }
            return false;
        }
    }

    // 2. Exact arbitrary-precision rational check (handles 1/2^99 != 1/2^98 AND compound decimals like `10^12 + 1 != 10^12`!)
    if let (Some(ra), Some(rb)) = (
        expr_to_exact_or_decimal_rational(gold, cfg),
        expr_to_exact_or_decimal_rational(pred, cfg),
    ) {
        if ra == rb {
            return true;
        }
        if gold.contains_float() || pred.contains_float() {
            if let (Some(qa), Some(qb)) = (
                round_rational_to_places(&ra, cfg.float_rounding),
                round_rational_to_places(&rb, cfg.float_rounding),
            ) {
                return qa == qb;
            }
        }
        return false;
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
        if let (Some(ga), Some(pb)) = (
            eval_real_const_budgeted(gold, cfg.budget.max_depth, eb),
            eval_real_const_budgeted(pred, cfg.budget.max_depth, eb),
        ) {
            if ga.is_infinite() || pb.is_infinite() {
                return ga == pb;
            }
            return approx_real_eq(ga, pb, eff_prec);
        }
        let empty = HashMap::new();
        if let (Some(ga), Some(pb)) = (
            eval_complex_budgeted(gold, &empty, 0, cfg.budget.max_depth, eb),
            eval_complex_budgeted(pred, &empty, 0, cfg.budget.max_depth, eb),
        ) {
            return approx_complex_eq(ga, pb, eff_prec);
        }
        return false;
    }

    // 3.5 Exact algebraic constant-shift check (`x^2 + 10^10` vs `x^2 + 1 + 10^10`)
    if !gold.free_symbols().is_empty() && gold.free_symbols() == pred.free_symbols() {
        let shift = simplify_basic(
            Expr::Add(vec![gold.clone(), Expr::Neg(Box::new(pred.clone()))]),
            &cfg.budget,
        );
        if shift.is_zero() {
            return true;
        }
        if shift.free_symbols().is_empty() && !shift.contains_nan_or_zoo() {
            if let Some(r) = eval_exact_rational(&shift, &cfg.budget, 0) {
                if !r.is_zero() {
                    return false;
                }
            }
        }
    }

    // 4. Independent multi-point probing across positive & negative reals (and complex fallback)
    probe_symbolic_equivalence(gold, pred, &vars.into_iter().collect::<Vec<_>>(), cfg, eb)
}

fn expr_to_exact_or_decimal_rational(expr: &Expr, cfg: &VerifyConfig) -> Option<BigRational> {
    expr_to_exact_or_decimal_rational_inner(expr, cfg, 0)
}

fn expr_to_exact_or_decimal_rational_inner(
    expr: &Expr,
    cfg: &VerifyConfig,
    depth: usize,
) -> Option<BigRational> {
    if depth > cfg.budget.max_depth {
        return None;
    }
    let check_bits = |r: &BigRational| -> Option<BigRational> {
        if r.numer().bits() > cfg.budget.max_bigint_bits
            || r.denom().bits() > cfg.budget.max_bigint_bits
        {
            None
        } else {
            Some(r.clone())
        }
    };
    let d = depth + 1;
    let r = match expr {
        Expr::Float(_, s) => decimal_str_to_rational(s)?,
        Expr::Percent(inner) => {
            let v = expr_to_exact_or_decimal_rational_inner(inner, cfg, d)?;
            v / BigRational::from_integer(100.into())
        }
        Expr::Neg(inner) => -expr_to_exact_or_decimal_rational_inner(inner, cfg, d)?,
        Expr::Add(terms) => {
            let mut sum = BigRational::from_integer(0.into());
            for t in terms {
                sum += expr_to_exact_or_decimal_rational_inner(t, cfg, d)?;
                check_bits(&sum)?;
            }
            sum
        }
        Expr::Mul(factors) => {
            let mut prod = BigRational::from_integer(1.into());
            for f in factors {
                prod *= expr_to_exact_or_decimal_rational_inner(f, cfg, d)?;
                check_bits(&prod)?;
            }
            prod
        }
        Expr::Div(a, b) => {
            let va = expr_to_exact_or_decimal_rational_inner(a, cfg, d)?;
            let vb = expr_to_exact_or_decimal_rational_inner(b, cfg, d)?;
            if vb == BigRational::from_integer(0.into()) {
                return None;
            }
            va / vb
        }
        other => eval_exact_rational(other, &cfg.budget, d)?,
    };
    check_bits(&r)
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
    if a == 0.0 || b == 0.0 {
        return diff <= rel_tol;
    }
    diff <= rel_tol * mag
}

fn approx_complex_eq(a: Complex64, b: Complex64, numeric_precision: usize) -> bool {
    if !a.re.is_finite() || !a.im.is_finite() || !b.re.is_finite() || !b.im.is_finite() {
        return false;
    }
    let scale = a.re.abs().max(a.im.abs()).max(b.re.abs()).max(b.im.abs());
    if scale == 0.0 {
        return true;
    }
    // Component-scaled norm prevents `norm()` overflow (`(15+15i)*1e307` vs `-(15+15i)*1e307`!)
    let sa = Complex64::new(a.re / scale, a.im / scale);
    let sb = Complex64::new(b.re / scale, b.im / scale);
    let digits = numeric_precision.clamp(6, 11) as i32;
    let rel_tol = 10_f64.powi(-digits);
    let diff = (sa - sb).norm();
    let mag = sa.norm().max(sb.norm());
    if !diff.is_finite() || !mag.is_finite() {
        return false;
    }
    if sa.norm() == 0.0 || sb.norm() == 0.0 {
        return diff * scale <= rel_tol;
    }
    diff <= rel_tol * mag
}

/// Evaluate `gold` and `pred` across algebraically independent positive & negative real samples
/// (and complex samples if real evaluation fails everywhere), rejecting domain mismatches.
fn probe_symbolic_equivalence(
    gold: &Expr,
    pred: &Expr,
    vars: &[String],
    cfg: &VerifyConfig,
    eb: &mut EvalBudget,
) -> bool {
    // Only force integer domain for FREE variables that actually appear in Sum/Prod bounds
    // (respecting lexical shadowing so `\sum_{x=1}^1 \sum_{k=1}^x 0` never forces outer `x` to be positive int!).
    let mut int_bound_vars = std::collections::BTreeSet::new();
    let empty_bound = std::collections::BTreeSet::new();
    collect_sum_prod_bound_vars(gold, &empty_bound, &mut int_bound_vars);
    collect_sum_prod_bound_vars(pred, &empty_bound, &mut int_bound_vars);

    // Skip real-only probing when either side uses complex-only operations (`i`, `conj`, `Re`, `Im`, `Arg`)
    // so `\overline{\overline{x}} == x` evaluates over C instead of triggering real-domain rejection,
    // while `\overline{x} == x` is still rejected over C!
    let force_complex = contains_complex_only_op(gold) || contains_complex_only_op(pred);

    // Phase A: 12 independent real probes + targeted probes for max threshold scale & distinct smaller scales!
    if !force_complex {
        let mut valid_real = 0usize;
        let mut domain_mismatch = 0usize;
        let base_samples = if !int_bound_vars.is_empty() { 8 } else { 12 };
        let has_overflowable_exp_hyp =
            contains_overflowable_exp_hyp(gold, 0) || contains_overflowable_exp_hyp(pred, 0);
        let mut max_threshold_scale = 0.0_f64;
        let mut raw_scales = Vec::new();
        collect_ast_threshold_scales(gold, false, 0, &mut max_threshold_scale, &mut raw_scales);
        collect_ast_threshold_scales(pred, false, 0, &mut max_threshold_scale, &mut raw_scales);
        // Unconditionally retain `max_threshold_scale`, then add up to 3 distinct smaller scales (descending).
        raw_scales.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let mut distinct_scales: Vec<f64> = Vec::new();
        if max_threshold_scale >= 12.0 {
            distinct_scales.push(max_threshold_scale);
        }
        for sc in raw_scales {
            if sc >= 12.0 && distinct_scales.iter().all(|&kept| (sc - kept).abs() > kept.min(sc) * 0.25) {
                distinct_scales.push(sc);
                if distinct_scales.len() >= 4 {
                    break;
                }
            }
        }
        let total_samples = base_samples + distinct_scales.len() * 2;
        const INT_BOUND_SCHEDULE: [f64; 8] = [1.0, 2.0, 3.0, 5.0, 7.0, 11.0, 15.0, 21.0];

        for s_idx in 0..total_samples {
            if !eb.tick() {
                return false;
            }
            let mut env = HashMap::with_capacity(vars.len());
            for (v_idx, vname) in vars.iter().enumerate() {
                let val = if int_bound_vars.contains(vname) {
                    INT_BOUND_SCHEDULE[(s_idx + v_idx) % INT_BOUND_SCHEDULE.len()]
                } else if s_idx >= base_samples {
                    let extra_idx = s_idx - base_samples;
                    let sc = distinct_scales[extra_idx / 2];
                    let seed = ((s_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03))
                        ^ ((v_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
                        ^ 0x9E37_79B9_7F4A_7C15;
                    let mag = sc + 1.7 + 4.3 * splitmix64_unit(seed);
                    if extra_idx % 2 == 0 { mag } else { -mag }
                } else {
                    sample_independent_real(s_idx, v_idx, true)
                };
                env.insert(vname.clone(), val);
            }
            match (
                eval_real_budgeted(gold, &env, 0, cfg.budget.max_depth, eb),
                eval_real_budgeted(pred, &env, 0, cfg.budget.max_depth, eb),
            ) {
                (Some(ga), Some(pb)) => {
                    if !approx_real_eq(ga, pb, 9) {
                        return false;
                    }
                    valid_real += 1;
                }
                (Some(_), None) | (None, Some(_)) => {
                    // On extra large-scale probes (`|x| > 16`), skip floating-point overflow from
                    // `exp`/`sinh`/`cosh` (e.g. `sqrt(1000+x^2) + sinh(x)/cosh(x)` vs `tanh(x)`),
                    // while still treating real-domain mismatches as rejections!
                    if s_idx >= base_samples && has_overflowable_exp_hyp {
                        continue;
                    }
                    domain_mismatch += 1;
                    if domain_mismatch >= 2 {
                        return false;
                    }
                }
                (None, None) => {}
            }
        }
        if domain_mismatch > 0 {
            return false;
        }
        if valid_real >= 4 {
            return true;
        }
    }

    // Phase B: Independent complex test points (only for complex-only expressions or expressions undefined on reals)
    let mut valid_complex = 0usize;
    let mut complex_mismatch = 0usize;
    for s_idx in 0..8usize {
        if !eb.tick() {
            return false;
        }
        let mut env = HashMap::with_capacity(vars.len());
        for (v_idx, vname) in vars.iter().enumerate() {
            if int_bound_vars.contains(vname) {
                let seed = ((s_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03))
                    ^ ((v_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
                let k = (3 + (splitmix64_unit(seed) * 7.0) as usize) as f64;
                env.insert(vname.clone(), Complex64::new(k, 0.0));
                continue;
            }
            let seed_re = ((s_idx as u64).wrapping_mul(0xA076_1D64_78BD_642F))
                ^ ((v_idx as u64).wrapping_mul(0xE703_7ED1_A0B4_28DB))
                ^ 0x1337_BEEF;
            let seed_im = seed_re.wrapping_add(0x8EBC_6AF0_9C88_C6E3);
            let seed_sgn = seed_im.wrapping_add(0x517C_C1B7_2722_0A95);
            let re = (splitmix64_unit(seed_re) * 6.0) - 3.0;
            let im_mag = 0.25 + splitmix64_unit(seed_im) * 2.5;
            // Independent per-(sample, var) imaginary sign (breaks `|Im(x)+Im(y)| == |Im(x)|+|Im(y)|`!)
            let im = if splitmix64_unit(seed_sgn) < 0.5 {
                im_mag
            } else {
                -im_mag
            };
            env.insert(vname.clone(), Complex64::new(re, im));
        }
        match (
            eval_complex_budgeted(gold, &env, 0, cfg.budget.max_depth, eb),
            eval_complex_budgeted(pred, &env, 0, cfg.budget.max_depth, eb),
        ) {
            (Some(ga), Some(pb)) => {
                if !approx_complex_eq(ga, pb, 9) {
                    return false;
                }
                valid_complex += 1;
            }
            (Some(_), None) | (None, Some(_)) => {
                complex_mismatch += 1;
                if complex_mismatch >= 2 {
                    return false;
                }
            }
            (None, None) => {}
        }
    }
    valid_complex >= 4 && complex_mismatch == 0
}

/// True if `expr` contains an exponential or hyperbolic op that can overflow f64 at large `|x|`
/// (excludes bounded `Tanh` so `max(300, x)` vs `max(300, tanh(x))` is never weakened!).
fn contains_overflowable_exp_hyp(expr: &Expr, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    let d = depth + 1;
    match expr {
        Expr::Func {
            kind:
                FuncKind::Exp
                | FuncKind::Sinh
                | FuncKind::Cosh
                | FuncKind::Coth
                | FuncKind::Sech
                | FuncKind::Csch,
            ..
        } => true,
        Expr::Neg(a) | Expr::Percent(a) => contains_overflowable_exp_hyp(a, d),
        Expr::Add(v) | Expr::Mul(v) => v.iter().any(|x| contains_overflowable_exp_hyp(x, d)),
        Expr::Div(a, b) | Expr::Pow(a, b) => {
            contains_overflowable_exp_hyp(a, d) || contains_overflowable_exp_hyp(b, d)
        }
        Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
            args.iter().any(|x| contains_overflowable_exp_hyp(x, d))
        }
        Expr::Piecewise(branches) => branches.iter().any(|(v, c)| {
            contains_overflowable_exp_hyp(v, d)
                || c.as_ref()
                    .is_some_and(|x| contains_overflowable_exp_hyp(x, d))
        }),
        _ => false,
    }
}

/// Collect the unconditional maximum threshold scale AND distinct threshold constants inside
/// discontinuous/branch ops (`Max`, `Min`, `Abs`, `Sqrt`, non-integer `Pow`, `Floor`, `Ceil`, `Mod`, `Sign`, `Piecewise`).
fn collect_ast_threshold_scales(
    expr: &Expr,
    in_threshold: bool,
    depth: usize,
    max_found: &mut f64,
    out: &mut Vec<f64>,
) {
    if depth > 32 {
        return;
    }
    let d = depth + 1;
    let record_c = |v: f64, max_found: &mut f64, out: &mut Vec<f64>| {
        let a = v.abs();
        if a.is_finite() && a >= 12.0 && a <= 1e4 {
            if a > *max_found {
                *max_found = a;
            }
            if out.len() < 64 {
                out.push(a);
            }
        }
    };
    match expr {
        Expr::Int(n) if in_threshold => {
            if let Ok(v) = n.to_string().parse::<f64>() {
                record_c(v, max_found, out);
            }
        }
        Expr::Float(f, _) if in_threshold => record_c(*f, max_found, out),
        Expr::Neg(a) | Expr::Percent(a) => {
            collect_ast_threshold_scales(a, in_threshold, d, max_found, out);
        }
        Expr::Add(v) | Expr::Mul(v) => {
            for x in v {
                collect_ast_threshold_scales(x, in_threshold, d, max_found, out);
            }
        }
        Expr::Div(a, b) => {
            collect_ast_threshold_scales(a, in_threshold, d, max_found, out);
            collect_ast_threshold_scales(b, in_threshold, d, max_found, out);
        }
        Expr::Pow(a, b) => {
            let non_int_exp = !matches!(b.as_ref(), Expr::Int(_));
            collect_ast_threshold_scales(a, in_threshold || non_int_exp, d, max_found, out);
            collect_ast_threshold_scales(b, in_threshold, d, max_found, out);
        }
        Expr::Func {
            kind:
                FuncKind::Max
                | FuncKind::Min
                | FuncKind::Abs
                | FuncKind::Sqrt
                | FuncKind::Floor
                | FuncKind::Ceil
                | FuncKind::Mod
                | FuncKind::Sign,
            args,
        } => {
            for x in args {
                collect_ast_threshold_scales(x, true, d, max_found, out);
            }
        }
        Expr::Piecewise(branches) => {
            for (v, c) in branches {
                collect_ast_threshold_scales(v, in_threshold, d, max_found, out);
                if let Some(cond) = c {
                    collect_ast_threshold_scales(cond, true, d, max_found, out);
                }
            }
        }
        Expr::Relation { lhs, rhs, .. } if in_threshold => {
            collect_ast_threshold_scales(lhs, true, d, max_found, out);
            collect_ast_threshold_scales(rhs, true, d, max_found, out);
        }
        Expr::And(v) if in_threshold => {
            for x in v {
                collect_ast_threshold_scales(x, true, d, max_found, out);
            }
        }
        _ => {}
    }
}

fn contains_complex_only_op(expr: &Expr) -> bool {
    match expr {
        Expr::Const(MathConst::I) => true,
        Expr::Func {
            kind: FuncKind::Conjugate | FuncKind::Re | FuncKind::Im | FuncKind::Arg,
            ..
        } => true,
        Expr::Neg(a) | Expr::Percent(a) | Expr::Transpose(a) => contains_complex_only_op(a),
        Expr::Add(v)
        | Expr::Mul(v)
        | Expr::Tuple(v)
        | Expr::FiniteSet(v)
        | Expr::And(v) => v.iter().any(contains_complex_only_op),
        Expr::Div(a, b) | Expr::Pow(a, b) | Expr::PlusMinus(a, b) => {
            contains_complex_only_op(a) || contains_complex_only_op(b)
        }
        Expr::Relation { lhs, rhs, .. } => {
            contains_complex_only_op(lhs) || contains_complex_only_op(rhs)
        }
        Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
            args.iter().any(contains_complex_only_op)
        }
        Expr::Sum {
            lower, upper, body, ..
        }
        | Expr::Prod {
            lower, upper, body, ..
        } => {
            contains_complex_only_op(lower)
                || contains_complex_only_op(upper)
                || contains_complex_only_op(body)
        }
        Expr::Derivative { body, .. } => contains_complex_only_op(body),
        Expr::Integral {
            lower, upper, body, ..
        } => {
            lower.as_deref().is_some_and(contains_complex_only_op)
                || upper.as_deref().is_some_and(contains_complex_only_op)
                || contains_complex_only_op(body)
        }
        Expr::Limit { point, body, .. } => {
            contains_complex_only_op(point) || contains_complex_only_op(body)
        }
        _ => false,
    }
}

/// Infer a consistent bijective variable renaming `pred_var -> gold_var` from parallel structural positions
/// (handles `(x, y)` vs `(b, a)` under `strict=False` without breaking `(x, x)` vs `(a, b)`!).
fn infer_symbol_bijection(
    gold: &Expr,
    pred: &Expr,
    expected_vars: usize,
) -> Option<HashMap<String, String>> {
    fn walk(
        g: &Expr,
        p: &Expr,
        g_bound: &std::collections::BTreeSet<String>,
        p_bound: &std::collections::BTreeSet<String>,
        fwd: &mut HashMap<String, String>,
        rev: &mut HashMap<String, String>,
    ) -> bool {
        match (g, p) {
            (Expr::Symbol(gs), Expr::Symbol(ps)) => {
                if g_bound.contains(gs) || p_bound.contains(ps) {
                    return true;
                }
                if let Some(prev_g) = fwd.get(ps) {
                    if prev_g != gs {
                        return false;
                    }
                } else if let Some(prev_p) = rev.get(gs) {
                    if prev_p != ps {
                        return false;
                    }
                } else {
                    fwd.insert(ps.clone(), gs.clone());
                    rev.insert(gs.clone(), ps.clone());
                }
                true
            }
            (Expr::Neg(a), Expr::Neg(b))
            | (Expr::Percent(a), Expr::Percent(b))
            | (Expr::Transpose(a), Expr::Transpose(b)) => walk(a, b, g_bound, p_bound, fwd, rev),
            (Expr::Div(a1, b1), Expr::Div(a2, b2))
            | (Expr::Pow(a1, b1), Expr::Pow(a2, b2))
            | (Expr::PlusMinus(a1, b1), Expr::PlusMinus(a2, b2))
            | (Expr::SetDiff(a1, b1), Expr::SetDiff(a2, b2)) => {
                walk(a1, a2, g_bound, p_bound, fwd, rev)
                    && walk(b1, b2, g_bound, p_bound, fwd, rev)
            }
            (Expr::Relation { lhs: l1, rhs: r1, .. }, Expr::Relation { lhs: l2, rhs: r2, .. }) => {
                walk(l1, l2, g_bound, p_bound, fwd, rev)
                    && walk(r1, r2, g_bound, p_bound, fwd, rev)
            }
            (
                Expr::Interval { start: s1, end: e1, .. },
                Expr::Interval { start: s2, end: e2, .. },
            ) => {
                walk(s1, s2, g_bound, p_bound, fwd, rev)
                    && walk(e1, e2, g_bound, p_bound, fwd, rev)
            }
            (Expr::Tuple(v1), Expr::Tuple(v2))
            | (Expr::Add(v1), Expr::Add(v2))
            | (Expr::Mul(v1), Expr::Mul(v2))
            | (Expr::FiniteSet(v1), Expr::FiniteSet(v2))
            | (Expr::Union(v1), Expr::Union(v2))
            | (Expr::Intersection(v1), Expr::Intersection(v2))
            | (Expr::And(v1), Expr::And(v2))
                if v1.len() == v2.len() =>
            {
                v1.iter()
                    .zip(v2.iter())
                    .all(|(x, y)| walk(x, y, g_bound, p_bound, fwd, rev))
            }
            (Expr::Func { kind: k1, args: a1 }, Expr::Func { kind: k2, args: a2 })
                if k1 == k2 && a1.len() == a2.len() =>
            {
                a1.iter()
                    .zip(a2.iter())
                    .all(|(x, y)| walk(x, y, g_bound, p_bound, fwd, rev))
            }
            (
                Expr::UndefinedFunc { name: n1, args: a1 },
                Expr::UndefinedFunc { name: n2, args: a2 },
            ) if n1 == n2 && a1.len() == a2.len() => a1
                .iter()
                .zip(a2.iter())
                .all(|(x, y)| walk(x, y, g_bound, p_bound, fwd, rev)),
            (
                Expr::Matrix { rows: r1, cols: c1, data: d1 },
                Expr::Matrix { rows: r2, cols: c2, data: d2 },
            ) if r1 == r2 && c1 == c2 && d1.len() == d2.len() => d1
                .iter()
                .zip(d2.iter())
                .all(|(x, y)| walk(x, y, g_bound, p_bound, fwd, rev)),
            _ => true,
        }
    }

    let mut fwd = HashMap::new();
    let mut rev = HashMap::new();
    let empty = std::collections::BTreeSet::new();
    if walk(gold, pred, &empty, &empty, &mut fwd, &mut rev) && fwd.len() == expected_vars {
        Some(fwd)
    } else {
        None
    }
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

fn collect_sum_prod_bound_vars(
    expr: &Expr,
    bound: &std::collections::BTreeSet<String>,
    out: &mut std::collections::BTreeSet<String>,
) {
    match expr {
        Expr::Sum {
            var,
            lower,
            upper,
            body,
        }
        | Expr::Prod {
            var,
            lower,
            upper,
            body,
        } => {
            for s in lower.free_symbols() {
                if !bound.contains(&s) {
                    out.insert(s);
                }
            }
            for s in upper.free_symbols() {
                if !bound.contains(&s) {
                    out.insert(s);
                }
            }
            let mut inner = bound.clone();
            inner.insert(var.clone());
            collect_sum_prod_bound_vars(body, &inner, out);
        }
        Expr::Integral {
            var,
            lower,
            upper,
            body,
        } => {
            if let Some(l) = lower {
                collect_sum_prod_bound_vars(l, bound, out);
            }
            if let Some(u) = upper {
                collect_sum_prod_bound_vars(u, bound, out);
            }
            let mut inner = bound.clone();
            if let Some(v) = Expr::resolved_integral_var(var, body) {
                inner.insert(v);
            }
            collect_sum_prod_bound_vars(body, &inner, out);
        }
        Expr::Limit {
            var, point, body, ..
        } => {
            collect_sum_prod_bound_vars(point, bound, out);
            let mut inner = bound.clone();
            inner.insert(var.clone());
            collect_sum_prod_bound_vars(body, &inner, out);
        }
        Expr::Neg(a) | Expr::Percent(a) => collect_sum_prod_bound_vars(a, bound, out),
        Expr::Add(v) | Expr::Mul(v) | Expr::Tuple(v) | Expr::FiniteSet(v) | Expr::And(v) => {
            for x in v {
                collect_sum_prod_bound_vars(x, bound, out);
            }
        }
        Expr::Div(a, b) | Expr::Pow(a, b) => {
            collect_sum_prod_bound_vars(a, bound, out);
            collect_sum_prod_bound_vars(b, bound, out);
        }
        Expr::Relation { lhs, rhs, .. } => {
            collect_sum_prod_bound_vars(lhs, bound, out);
            collect_sum_prod_bound_vars(rhs, bound, out);
        }
        Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
            for a in args {
                collect_sum_prod_bound_vars(a, bound, out);
            }
        }
        _ => {}
    }
}
