//! Rust unit & adversarial tests for lexer, parser, normalizer, extractor, and verifier.

use crate::config::{
    BudgetConfig, ExprExtractionConfig, ExtractionMode, ExtractionTarget, FallbackMode,
    LatexExtractionConfig, VerifyConfig,
};
use crate::extractor::extract_and_parse;
use crate::verifier::verify_items;

fn check(gold: &str, pred: &str) -> bool {
    let targets = vec![
        ExtractionTarget::Latex(LatexExtractionConfig {
            boxed_match_priority: 0,
            ..Default::default()
        }),
        ExtractionTarget::Expr(ExprExtractionConfig::default()),
    ];
    let budget = BudgetConfig::default();
    let g = extract_and_parse(gold, &targets, FallbackMode::FirstMatch, ExtractionMode::AnyMatch, &budget);
    let p = extract_and_parse(pred, &targets, FallbackMode::FirstMatch, ExtractionMode::AnyMatch, &budget);
    verify_items(&g, &p, &VerifyConfig::default())
}

#[test]
fn test_basic_fractions_and_decimals() {
    assert!(check(r"$\frac{1}{2}$", r"The final answer is $\boxed{0.5}$."));
    assert!(check(r"$\frac{\sqrt{2}}{2}$", r"\[\boxed{\frac{1}{\sqrt{2}}}\]"));
    assert!(check(r"$\frac{1}{12}$", r"$0.0833333333333333$"));
    assert!(!check(r"$\frac{1}{2^{99}}$", r"$\frac{1}{2^{98}}$"));
    assert!(!check(r"$1 - \frac{1}{\mathrm{e}}$", r"$1 + \frac{1}{\mathrm{e}}$"));
}

#[test]
fn test_algebra_and_trig() {
    assert!(check(r"$x^2 + 2x + 1$", r"Answer: $(x+1)^2$"));
    assert!(check(r"$\tan^2(y)+1$", r"$\sec^2(y)$"));
    assert!(check(r"$2 \sin b \cos a$", r"\[\sin(a+b) - \sin(a-b)\]"));
    assert!(!check(r"$x+2n+1$", r"$x+1$"));
}

#[test]
fn test_sets_intervals_and_relations() {
    assert!(check(r"$1\leq|z|\leq \frac{3}{2}$", r"$z \in \left[-\frac{3}{2}, -1\right] \cup \left[1, \frac{3}{2}\right]$"));
    assert!(check(r"$x^2/4 + y^2/3 = 1$", r"$x^2/16 + y^2/12 = 1/4$"));
    assert!(check(r"$x \leq 5$", r"$5 \geq x$"));
    assert!(check(r"$x < 1$", r"$-x > -1$"));
    assert!(!check(r"$x < 1$", r"$x > -1$"));
    assert!(check(r"$\pm 2021$", r"${-2021, 2021}$"));
    assert!(!check(r"$\pm 2021$", r"$2021$"));
}

#[test]
fn test_adversarial_budgets_never_hang() {
    let deep_parens = format!("${}{}$", "(".repeat(2000), ")".repeat(2000));
    let huge_tower = r"$\boxed{9^{9^{9^{9^{9}}}}}$";
    let nested_frac = format!("${}1{}$", r"\frac{1}{".repeat(500), "}".repeat(500));
    let unclosed_boxed = format!(r"\boxed{{{}", r"\frac{1}{2} + ".repeat(500));

    let t0 = std::time::Instant::now();
    let _ = check("$1$", &deep_parens);
    let _ = check("$1$", huge_tower);
    let _ = check("$1$", &nested_frac);
    let _ = check("$1$", &unclosed_boxed);
    assert!(t0.elapsed().as_millis() < 200, "Adversarial cases took {:?}", t0.elapsed());
}

#[test]
fn test_rust_api_safety_and_numeric_edge_cases() {
    use crate::ast::{Expr, FuncKind};
    use crate::normalizer::find_matching_brace;
    use crate::numeric::{decimal_str_to_rational, eval_derivative_real, eval_real_const};
    use crate::simplify::simplify_basic;
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use std::collections::HashMap;

    // Public API bounds safety
    assert_eq!(find_matching_brace(b"{", 0, 2), None);
    let malformed = Expr::Transpose(Box::new(Expr::Matrix {
        rows: 1,
        cols: 1,
        data: vec![],
    }));
    let _ = simplify_basic(malformed, &BudgetConfig::default());

    // P0-06: i32::MIN exponent overflow
    assert_eq!(decimal_str_to_rational("1e-2147483648"), None);

    // P1-14: |x| nondifferentiable at x=0 must return None, not 0 via central difference
    let abs_x = Expr::Func {
        kind: FuncKind::Abs,
        args: vec![Expr::Symbol("x".into())],
    };
    let mut env = HashMap::new();
    env.insert("x".to_string(), 0.0);
    assert_eq!(eval_derivative_real(&abs_x, "x", 1, &env, 0, 64), None);

    // P2-04: large rational (2^600 + 1) / 2^1200 must evaluate accurately (~2^-600), not 0
    let numer = (BigInt::from(1u32) << 600) + BigInt::from(1u32);
    let denom = BigInt::from(1u32) << 1200;
    let r = BigRational::new(numer, denom);
    let v = eval_real_const(&Expr::Rational(r)).expect("finite sub-power-of-two rational");
    let expected = 2.0_f64.powi(-600);
    assert!((v - expected).abs() <= 1e-12 * expected);
}

#[test]
fn test_astra_round3_direct_ast_and_normalizer_regressions() {
    use crate::ast::{Expr, FuncKind};
    use crate::config::NormalizationConfig;
    use crate::normalizer::normalize_latex;
    use crate::verifier::expr_eq;

    let norm_cfg = NormalizationConfig::default();
    let vcfg = VerifyConfig::default();

    // Pass A #3, #4, #8, #9: normalizer regressions
    assert_eq!(normalize_latex(r"\sqrt\pi", &norm_cfg), r"\sqrt{\pi}");
    assert_eq!(normalize_latex("1 + sqrt(9)", &norm_cfg), r"1 +\sqrt{9}");
    assert_eq!(normalize_latex("5 cm 2", &norm_cfg), "5");
    assert_eq!(normalize_latex("1+\t.25", &norm_cfg), "1+ 0.25");

    // Pass B #14 (Expr::Float(NaN) PartialEq vs cmp_structural consistency)
    let nan1 = Expr::Float(f64::NAN, "NaN".into());
    let nan2 = Expr::Float(f64::NAN, "NaN".into());
    assert_eq!(nan1 == nan2, nan1.cmp_structural(&nan2) == std::cmp::Ordering::Equal);
    // Verifier still rejects NaN == NaN
    assert!(!expr_eq(&nan1, &nan2, &vcfg, 0));

    // Pass B #1 (double conjugate over C vs single conjugate)
    let x = Expr::Symbol("x".into());
    let conj_x = Expr::Func {
        kind: FuncKind::Conjugate,
        args: vec![x.clone()],
    };
    let conj_conj_x = Expr::Func {
        kind: FuncKind::Conjugate,
        args: vec![conj_x.clone()],
    };
    assert!(expr_eq(&x, &conj_conj_x, &vcfg, 0));
    assert!(!expr_eq(&x, &conj_x, &vcfg, 0));

    // Pass B #6: d/dx cbrt(x^3) evaluated at x = 0 == 1
    let sum_deriv = Expr::Sum {
        var: "x".into(),
        lower: Box::new(Expr::int(0)),
        upper: Box::new(Expr::int(0)),
        body: Box::new(Expr::Derivative {
            var: "x".into(),
            order: 1,
            body: Box::new(Expr::Func {
                kind: FuncKind::Cbrt,
                args: vec![Expr::Pow(Box::new(Expr::Symbol("x".into())), Box::new(Expr::int(3)))],
            }),
        }),
    };
    assert!(expr_eq(&Expr::int(1), &sum_deriv, &vcfg, 0));

    // Pass B #13: direct unsimplified Matrix vs Transpose
    let col = Expr::Matrix {
        rows: 2,
        cols: 1,
        data: vec![Expr::int(1), Expr::int(2)],
    };
    let row_t = Expr::Transpose(Box::new(Expr::Matrix {
        rows: 1,
        cols: 2,
        data: vec![Expr::int(1), Expr::int(2)],
    }));
    assert!(expr_eq(&col, &row_t, &vcfg, 0));

    // Pass B #11: redundant inequality in Expr::And conjunction
    let x_gt_0 = Expr::Relation {
        op: crate::ast::RelOp::Gt,
        lhs: Box::new(Expr::Symbol("x".into())),
        rhs: Box::new(Expr::int(0)),
    };
    let x_lt_2 = Expr::Relation {
        op: crate::ast::RelOp::Lt,
        lhs: Box::new(Expr::Symbol("x".into())),
        rhs: Box::new(Expr::int(2)),
    };
    let x_lt_3 = Expr::Relation {
        op: crate::ast::RelOp::Lt,
        lhs: Box::new(Expr::Symbol("x".into())),
        rhs: Box::new(Expr::int(3)),
    };
    assert!(expr_eq(
        &Expr::And(vec![x_gt_0.clone(), x_lt_2.clone()]),
        &Expr::And(vec![x_gt_0, x_lt_2, x_lt_3]),
        &vcfg,
        0
    ));

    // Pass B #16: implicit Integral { var: None } binds `x` consistently
    let imp_int = Expr::Integral {
        var: None,
        lower: Some(Box::new(Expr::int(0))),
        upper: Some(Box::new(Expr::int(1))),
        body: Box::new(Expr::Symbol("x".into())),
    };
    assert!(imp_int.free_symbols().is_empty());
    assert!(expr_eq(&Expr::Float(0.5, "0.5".into()), &imp_int, &vcfg, 0));
}

#[test]
fn test_astra_round4_panics_budgets_and_soundness() {
    use crate::ast::{Expr, FuncKind, MathConst, RelOp};
    use crate::config::EvalBudget;
    use crate::simplify::simplify_basic;
    use crate::verifier::expr_eq;

    let bcfg = BudgetConfig::default();
    let vcfg = VerifyConfig::default();

    // P0-71: malformed Matrix must NOT panic in det/trace/rank/add
    let bad_m = Expr::Matrix {
        rows: 1,
        cols: 1,
        data: vec![],
    };
    let _ = simplify_basic(Expr::Func { kind: FuncKind::Det, args: vec![bad_m.clone()] }, &bcfg);
    let _ = simplify_basic(Expr::Func { kind: FuncKind::Trace, args: vec![bad_m.clone()] }, &bcfg);
    let _ = simplify_basic(Expr::Func { kind: FuncKind::Rank, args: vec![bad_m.clone()] }, &bcfg);
    assert!(!expr_eq(
        &Expr::Matrix { rows: 1, cols: 1, data: vec![Expr::int(1)] },
        &Expr::Add(vec![Expr::Matrix { rows: 1, cols: 1, data: vec![Expr::int(1)] }, bad_m]),
        &vcfg,
        0
    ));

    // P0-73: deeply nested implicit integrals must resolve in O(n), not O(2^n)!
    let mut nested = Expr::Symbol("x".into());
    for _ in 0..40 {
        nested = Expr::Integral {
            var: None,
            lower: Some(Box::new(Expr::int(0))),
            upper: Some(Box::new(Expr::int(1))),
            body: Box::new(nested),
        };
    }
    let t0 = std::time::Instant::now();
    assert!(nested.free_symbols().is_empty());
    assert!(t0.elapsed().as_millis() < 50);

    // P0-74: nested symbolic 3x3 determinant must stay bounded
    let mut det_expr = Expr::Symbol("x".into());
    for _ in 0..20 {
        det_expr = Expr::Func {
            kind: FuncKind::Det,
            args: vec![Expr::Matrix {
                rows: 3,
                cols: 3,
                data: vec![
                    Expr::int(1), Expr::int(1), Expr::int(1),
                    det_expr, Expr::int(1), Expr::int(1),
                    Expr::int(1), Expr::int(1), Expr::int(1),
                ],
            }],
        };
    }
    let t1 = std::time::Instant::now();
    let _ = simplify_basic(det_expr, &bcfg);
    assert!(t1.elapsed().as_millis() < 200);

    // P1-02: EvalBudget immediately honors already-expired deadline
    let mut eb = EvalBudget::from_config(&bcfg, Some(std::time::Instant::now()));
    assert!(!eb.tick());

    // P0-02 (Pass B): independent equation systems are NOT equality chains
    let sys1 = Expr::And(vec![
        Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("x".into())), rhs: Box::new(Expr::int(1)) },
        Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("y".into())), rhs: Box::new(Expr::int(2)) },
    ]);
    let sys2 = Expr::And(vec![
        Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("x".into())), rhs: Box::new(Expr::int(1)) },
        Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("z".into())), rhs: Box::new(Expr::int(2)) },
    ]);
    assert!(!expr_eq(&sys1, &sys2, &vcfg, 0));

    // P0-69: identical raw Div(1, 0) rejected
    let raw_div0 = Expr::Div(Box::new(Expr::int(1)), Box::new(Expr::int(0)));
    assert!(!expr_eq(&raw_div0, &raw_div0, &vcfg, 0));

    // P0-67 & P0-68: unevaluated matrix power^0 != 1, and noncommutative A^17 * B^17 != B^17 * A^17
    let i2 = Expr::Matrix {
        rows: 2,
        cols: 2,
        data: vec![Expr::int(1), Expr::int(0), Expr::int(0), Expr::int(1)],
    };
    let pow0 = Expr::Pow(
        Box::new(Expr::Pow(Box::new(i2), Box::new(Expr::int(17)))),
        Box::new(Expr::int(0)),
    );
    assert_ne!(simplify_basic(pow0, &bcfg), Expr::one());

    // P0-41: huge opposite complex numbers must NOT compare equal via inf <= inf
    let scale = Expr::Pow(Box::new(Expr::int(10)), Box::new(Expr::int(307)));
    let c_pos = Expr::Mul(vec![
        Expr::Add(vec![Expr::int(15), Expr::Mul(vec![Expr::int(15), Expr::Const(MathConst::I)])]),
        scale.clone(),
    ]);
    let c_neg = Expr::Neg(Box::new(c_pos.clone()));
    assert!(!expr_eq(&c_pos, &c_neg, &vcfg, 0));

    // P1-79: exhausted eval budget must NOT fail open on `sin(0) = 1` vs `1`
    let tiny_cfg = VerifyConfig {
        budget: BudgetConfig { max_eval_steps: 1, ..bcfg },
        ..vcfg
    };
    let sin0_eq_1 = Expr::Relation {
        op: RelOp::Eq,
        lhs: Box::new(Expr::Func { kind: FuncKind::Sin, args: vec![Expr::int(0)] }),
        rhs: Box::new(Expr::int(1)),
    };
    assert!(!expr_eq(&Expr::int(1), &sin0_eq_1, &tiny_cfg, 0));
}

#[test]
fn test_astra_round5_regressions() {
    use crate::ast::{Expr, LimitDir, MathConst, RelOp};
    use crate::simplify::simplify_basic;
    use crate::verifier::expr_eq;

    let bcfg = BudgetConfig::default();
    let vcfg = VerifyConfig::default();

    // Pass B #8: non-chain And(x=1, y=2) vs 2, contradictory gold And(x=1, 1=2) vs x=2,
    // and extra symbolic constraint x=y=2 vs x=2
    let x_eq_1 = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("x".into())), rhs: Box::new(Expr::int(1)) };
    let y_eq_2 = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("y".into())), rhs: Box::new(Expr::int(2)) };
    let x_eq_2 = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("x".into())), rhs: Box::new(Expr::int(2)) };
    let one_eq_2 = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::int(1)), rhs: Box::new(Expr::int(2)) };
    let x_eq_y = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("x".into())), rhs: Box::new(Expr::Symbol("y".into())) };
    assert!(!expr_eq(&Expr::int(2), &Expr::And(vec![x_eq_1.clone(), y_eq_2.clone()]), &vcfg, 0));
    assert!(!expr_eq(&Expr::And(vec![x_eq_1, one_eq_2]), &x_eq_2, &vcfg, 0));
    assert!(!expr_eq(&x_eq_2, &Expr::And(vec![x_eq_y, y_eq_2]), &vcfg, 0));

    // Pass B #10: budget exhaustion on symbolic-LHS equation must NOT fail open
    let tiny_cfg = VerifyConfig {
        budget: BudgetConfig { max_eval_steps: 2, ..bcfg },
        ..vcfg
    };
    let x_minus_x_eq_1 = Expr::Relation {
        op: RelOp::Eq,
        lhs: Box::new(Expr::Add(vec![
            Expr::Symbol("x".into()),
            Expr::Neg(Box::new(Expr::Symbol("x".into()))),
        ])),
        rhs: Box::new(Expr::int(1)),
    };
    assert!(!expr_eq(&Expr::int(1), &x_minus_x_eq_1, &tiny_cfg, 0));

    // Pass B #11: exact decimal nonzero residual `0 = 1e-13` must NOT equal `1 = 1`
    let one_eq_one = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::int(1)), rhs: Box::new(Expr::int(1)) };
    let zero_eq_tiny = Expr::Relation {
        op: RelOp::Eq,
        lhs: Box::new(Expr::int(0)),
        rhs: Box::new(Expr::Float(1e-13, "1e-13".into())),
    };
    assert!(!expr_eq(&one_eq_one, &zero_eq_tiny, &vcfg, 0));

    // Pass B #15: exact decimal endpoints in intervals (`0.1 == 1/10`)
    let x_ge_01 = Expr::Relation {
        op: RelOp::Ge,
        lhs: Box::new(Expr::Symbol("x".into())),
        rhs: Box::new(Expr::Float(0.1, "0.1".into())),
    };
    let x_le_tenth = Expr::Relation {
        op: RelOp::Le,
        lhs: Box::new(Expr::Symbol("x".into())),
        rhs: Box::new(Expr::Div(Box::new(Expr::int(1)), Box::new(Expr::int(10)))),
    };
    let tenth_cond = Expr::And(vec![x_ge_01, x_le_tenth]);
    assert!(!expr_eq(&tenth_cond, &Expr::EmptySet, &vcfg, 0));
    assert!(expr_eq(
        &tenth_cond,
        &Expr::FiniteSet(vec![Expr::Div(Box::new(Expr::int(1)), Box::new(Expr::int(10)))]),
        &vcfg,
        0
    ));

    // Pass B #16: unevaluated matrix power must NOT commute with another matrix
    let mat_a = Expr::Matrix {
        rows: 2,
        cols: 2,
        data: vec![Expr::int(1), Expr::int(1), Expr::int(0), Expr::int(0)],
    };
    let mat_b = Expr::Matrix {
        rows: 2,
        cols: 2,
        data: vec![Expr::int(1), Expr::int(0), Expr::int(0), Expr::int(0)],
    };
    let a17 = Expr::Pow(Box::new(mat_a), Box::new(Expr::int(17)));
    let ab = Expr::Mul(vec![a17.clone(), mat_b.clone()]);
    let ba = Expr::Mul(vec![mat_b, a17]);
    assert!(!expr_eq(&ab, &ba, &vcfg, 0));

    // Pass B #20: definite integral over `[2^53, 2^53 + 1]` must NOT collapse to 0
    let p53 = Expr::Pow(Box::new(Expr::int(2)), Box::new(Expr::int(53)));
    let p53_plus_1 = Expr::Add(vec![p53.clone(), Expr::int(1)]);
    let unit_int = Expr::Integral {
        var: Some("x".into()),
        lower: Some(Box::new(p53)),
        upper: Some(Box::new(p53_plus_1)),
        body: Box::new(Expr::int(1)),
    };
    assert!(!expr_eq(&Expr::int(0), &unit_int, &vcfg, 0));

    // Pass B #21: huge `And` relation comparisons must honor eval budget without quadratic blowup
    let mut big_sum_terms = Vec::with_capacity(200);
    for _ in 0..200 {
        big_sum_terms.push(Expr::int(1));
    }
    let big_rhs = Expr::Add(big_sum_terms);
    let r_zero = Expr::Relation { op: RelOp::Gt, lhs: Box::new(Expr::Symbol("x".into())), rhs: Box::new(Expr::int(0)) };
    let r_big = Expr::Relation { op: RelOp::Gt, lhs: Box::new(Expr::Symbol("x".into())), rhs: Box::new(big_rhs) };
    let mut lhs_and = Vec::with_capacity(320);
    let mut rhs_and = Vec::with_capacity(320);
    for _ in 0..160 {
        lhs_and.push(r_zero.clone());
        rhs_and.push(r_big.clone());
    }
    for _ in 0..160 {
        lhs_and.push(r_big.clone());
        rhs_and.push(r_zero.clone());
    }
    let budget_1 = VerifyConfig {
        budget: BudgetConfig { max_eval_steps: 1, ..bcfg },
        ..vcfg
    };
    let t0 = std::time::Instant::now();
    let _ = expr_eq(&Expr::And(lhs_and), &Expr::And(rhs_and), &budget_1, 0);
    assert!(t0.elapsed().as_millis() < 50);

    // Pass B #22: `0 * lim_{t->0} t` must stay evaluable to `0` (not `NaN`),
    // while `0 * lim_{t->oo} t` stays rejected
    let lim_zero = Expr::Limit {
        var: "t".into(),
        point: Box::new(Expr::int(0)),
        dir: LimitDir::Both,
        body: Box::new(Expr::Symbol("t".into())),
    };
    let zero_times_lim = Expr::Mul(vec![Expr::int(0), lim_zero]);
    assert_ne!(simplify_basic(zero_times_lim.clone(), &bcfg), Expr::Const(MathConst::NaN));
    assert!(expr_eq(&Expr::int(0), &zero_times_lim, &vcfg, 0));
}

#[test]
fn test_astra_round6_regressions() {
    use crate::ast::{Expr, FuncKind, LimitDir, MathConst, RelOp};
    use crate::normalizer::extract_boxed_content;
    use crate::config::BoxedMode;
    use crate::numeric::eval_exact_rational;
    use crate::parser::{parse_latex_expr, parse_plain_expr};
    use crate::simplify::simplify_basic;
    use crate::verifier::expr_eq;

    let bcfg = BudgetConfig::default();
    let vcfg = VerifyConfig::default();

    // Pass A P0-01..05 & P1-01: linear time on pathological scanner inputs
    let t0 = std::time::Instant::now();
    let s_boxed = r"\boxed{1}".repeat(2000);
    let _ = extract_boxed_content(&s_boxed, BoxedMode::All);
    let _ = crate::lexer::tokenize(&r"\text{".repeat(2000), &bcfg, false);
    assert!(t0.elapsed().as_millis() < 200);

    // Pass A P1-02: AST node & depth budgets enforced on chained relations and left-nested `/`
    let small_nodes = BudgetConfig { max_ast_nodes: 5, ..bcfg };
    assert!(parse_latex_expr("0<x<1", &small_nodes).is_err());
    let deep_div = format!("1{}", "/1".repeat(100));
    assert!(parse_latex_expr(&deep_div, &bcfg).is_err());

    // Pass A P0-16, P0-17, P0-18, P1-03: max(1,200), x^2_1, \int_0^1 1+x dx, (1,2];(3,4]
    assert_eq!(
        simplify_basic(parse_plain_expr("max(1,200)", &bcfg).unwrap(), &bcfg),
        Expr::Func { kind: FuncKind::Max, args: vec![Expr::int(1), Expr::int(200)] }
    );
    assert_eq!(
        parse_latex_expr("x^2_1", &bcfg).unwrap(),
        parse_latex_expr("x_1^2", &bcfg).unwrap()
    );
    let int_add = parse_latex_expr(r"\int_0^1 1+x\,dx", &bcfg).unwrap();
    assert!(expr_eq(&Expr::Rational(num_rational::BigRational::new(3.into(), 2.into())), &int_add, &vcfg, 0));
    assert!(parse_latex_expr("(1,2];(3,4]", &bcfg).is_ok());

    // Pass B P0-01, P0-02, P0-03, P0-04, P0-05: equation/chain & undefined-op soundness
    let x_eq_y = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("x".into())), rhs: Box::new(Expr::Symbol("y".into())) };
    let y_eq_2 = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("y".into())), rhs: Box::new(Expr::int(2)) };
    let x_eq_2 = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("x".into())), rhs: Box::new(Expr::int(2)) };
    assert!(!expr_eq(&Expr::And(vec![x_eq_y, y_eq_2]), &x_eq_2, &vcfg, 0));

    let x_plus_1 = Expr::Add(vec![Expr::Symbol("x".into()), Expr::int(1)]);
    let x_eq_xp1 = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::Symbol("x".into())), rhs: Box::new(x_plus_1.clone()) };
    let xp1_eq_0 = Expr::Relation { op: RelOp::Eq, lhs: Box::new(x_plus_1.clone()), rhs: Box::new(Expr::int(0)) };
    assert!(!expr_eq(&Expr::int(0), &Expr::And(vec![x_eq_xp1.clone(), xp1_eq_0]), &vcfg, 0));
    assert!(!expr_eq(&x_plus_1, &x_eq_xp1, &vcfg, 0));

    let huge_eq = Expr::Relation {
        op: RelOp::Eq,
        lhs: Box::new(Expr::Pow(Box::new(Expr::int(2)), Box::new(Expr::int(4096)))),
        rhs: Box::new(Expr::int(1)),
    };
    assert!(!expr_eq(&Expr::int(1), &huge_eq, &vcfg, 0));

    let abs_neg = Expr::Relation {
        op: RelOp::Eq,
        lhs: Box::new(Expr::Func { kind: FuncKind::Abs, args: vec![Expr::Symbol("x".into())] }),
        rhs: Box::new(Expr::int(-1)),
    };
    assert!(!expr_eq(&abs_neg, &Expr::int(-1), &vcfg, 0));
    assert!(!expr_eq(&Expr::FiniteSet(vec![Expr::int(-1)]), &Expr::FiniteSet(vec![abs_neg]), &vcfg, 0));

    let div0 = Expr::Div(Box::new(Expr::int(1)), Box::new(Expr::int(0)));
    let mat_div0 = Expr::Matrix { rows: 1, cols: 1, data: vec![div0.clone()] };
    assert!(!expr_eq(&mat_div0, &mat_div0, &vcfg, 0));
    let ln_div0 = Expr::Func { kind: FuncKind::Ln, args: vec![div0] };
    assert!(!expr_eq(&ln_div0, &ln_div0, &vcfg, 0));

    // Pass B P0-12: structural undefined_func_apps avoids Display collisions
    let set_x = Expr::FiniteSet(vec![Expr::Symbol("x".into())]);
    let set_1 = Expr::FiniteSet(vec![Expr::int(1)]);
    let set_2 = Expr::FiniteSet(vec![Expr::int(2)]);
    let arg_a = Expr::Intersection(vec![Expr::Union(vec![set_x.clone(), set_1.clone()]), set_2.clone()]);
    let arg_b = Expr::Union(vec![set_x, Expr::Intersection(vec![set_1, set_2])]);
    let fa_eq_0 = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::UndefinedFunc { name: "f".into(), args: vec![arg_a] }), rhs: Box::new(Expr::int(0)) };
    let fb_eq_0 = Expr::Relation { op: RelOp::Eq, lhs: Box::new(Expr::UndefinedFunc { name: "f".into(), args: vec![arg_b] }), rhs: Box::new(Expr::int(0)) };
    assert!(!expr_eq(&fa_eq_0, &fb_eq_0, &vcfg, 0));

    // Pass B P0-30: limit budget exhaustion must NOT turn finite limit into infinity!
    let finite_peak = Expr::Limit {
        var: "x".into(),
        point: Box::new(Expr::int(0)),
        dir: LimitDir::Plus,
        body: Box::new(Expr::Div(
            Box::new(Expr::int(1)),
            Box::new(Expr::Add(vec![
                Expr::Pow(Box::new(Expr::Symbol("x".into())), Box::new(Expr::int(2))),
                Expr::Float(1e-20, "1e-20".into()),
            ])),
        )),
    };
    for steps in [1usize, 5, 20, 50, 120, 180, 220, 300] {
        let cfg_b = VerifyConfig { budget: BudgetConfig { max_eval_steps: steps, ..bcfg }, ..vcfg };
        assert!(!expr_eq(&Expr::Const(MathConst::Infinity), &finite_peak, &cfg_b, 0));
    }

    // Pass B P0-32, P0-34, P0-35, P0-37, P0-44
    let mat_a = Expr::Matrix { rows: 2, cols: 2, data: vec![Expr::int(1), Expr::int(1), Expr::int(0), Expr::int(0)] };
    let mat_b = Expr::Matrix { rows: 2, cols: 2, data: vec![Expr::int(1), Expr::int(0), Expr::int(0), Expr::int(0)] };
    let half_a = Expr::Div(Box::new(mat_a), Box::new(Expr::int(2)));
    assert!(!expr_eq(&Expr::Mul(vec![half_a.clone(), mat_b.clone()]), &Expr::Mul(vec![mat_b, half_a]), &vcfg, 0));
    assert_eq!(simplify_basic(Expr::Mul(vec![Expr::int(0), Expr::Pow(Box::new(Expr::int(0)), Box::new(Expr::int(-1)))]), &bcfg), Expr::Const(MathConst::NaN));
    let pi_iv = Expr::Interval {
        start: Box::new(Expr::Const(MathConst::Pi)),
        end: Box::new(Expr::Add(vec![Expr::Const(MathConst::Pi), Expr::Div(Box::new(Expr::int(1)), Box::new(Expr::Pow(Box::new(Expr::int(10)), Box::new(Expr::int(20)))))])),
        left_open: false,
        right_open: true,
    };
    assert!(!expr_eq(&pi_iv, &Expr::EmptySet, &vcfg, 0));
    let iv_10 = Expr::Interval { start: Box::new(Expr::int(-10)), end: Box::new(Expr::int(10)), left_open: false, right_open: false };
    let f0 = Expr::UndefinedFunc { name: "f".into(), args: vec![Expr::int(0)] };
    assert!(!expr_eq(&Expr::Union(vec![iv_10.clone(), Expr::FiniteSet(vec![f0])]), &iv_10, &vcfg, 0));
    let max_depth_cfg = BudgetConfig { max_depth: usize::MAX, ..bcfg };
    assert_eq!(eval_exact_rational(&Expr::int(1), &max_depth_cfg, usize::MAX), None);

    // Round-7 diff regressions (P1 #1..#7 + P2s):
    // 1. Iterative structural_id: deep nested `UndefinedFunc` args must NOT collide at depth > 64
    let deep_suffix = "/2*3".repeat(33);
    let fa = parse_latex_expr(&format!("f(x{})=0", deep_suffix), &bcfg).unwrap();
    let fb = parse_latex_expr(&format!("f(x^2{})=0", deep_suffix), &bcfg).unwrap();
    assert!(!expr_eq(&fa, &fb, &vcfg, 0));

    // 2. Degree marker enforces max_depth and all 4 generated AST nodes
    let deg_spam = format!(r"\sin(1{})", "°".repeat(500));
    assert!(parse_latex_expr(&deg_spam, &bcfg).is_err());
    let tight_nodes = BudgetConfig { max_ast_nodes: 4, ..bcfg };
    assert!(parse_latex_expr(r"\sin(30°)", &tight_nodes).is_err());

    // 3. Exact Euclidean Mod matches real rem_euclid (`5 mod -3 == 2`)
    let mod_expr = Expr::Func { kind: FuncKind::Mod, args: vec![Expr::int(5), Expr::int(-3)] };
    assert_eq!(eval_exact_rational(&mod_expr, &bcfg, 0), Some(num_rational::BigRational::from_integer(2.into())));
    assert!(expr_eq(&mod_expr, &Expr::int(2), &vcfg, 0));
    assert!(!expr_eq(&mod_expr, &Expr::int(-1), &vcfg, 0));

    // 4. Empty vs nonempty near-coincident intervals (`[π + 1/10^12, π)` vs `[π, π + 1/10^12)`)
    let pi_plus_eps = Expr::Add(vec![
        Expr::Const(MathConst::Pi),
        Expr::Div(Box::new(Expr::int(1)), Box::new(Expr::Pow(Box::new(Expr::int(10)), Box::new(Expr::int(12))))),
    ]);
    let iv_empty = Expr::Interval {
        start: Box::new(pi_plus_eps.clone()),
        end: Box::new(Expr::Const(MathConst::Pi)),
        left_open: false,
        right_open: true,
    };
    let iv_nonempty = Expr::Interval {
        start: Box::new(Expr::Const(MathConst::Pi)),
        end: Box::new(pi_plus_eps),
        left_open: false,
        right_open: true,
    };
    assert!(!expr_eq(&iv_empty, &iv_nonempty, &vcfg, 0));
    assert!(expr_eq(&iv_empty, &Expr::EmptySet, &vcfg, 0));

    // 5. AST-guided scale ignores outer additive constant (`1000 + tanh(x)` == `1000 + sinh(x)/cosh(x)`)
    let lhs_tanh = parse_latex_expr(r"1000 + \tanh(x)", &bcfg).unwrap();
    let rhs_tanh = parse_latex_expr(r"1000 + \frac{\sinh(x)}{\cosh(x)}", &bcfg).unwrap();
    assert!(expr_eq(&lhs_tanh, &rhs_tanh, &vcfg, 0));

    // 6. P2s: unary `abs(1,200)`, `x^2_{n+1} == x_{n+1}^2`, O(n) `\bar{` * 2000, aligned node charge
    assert_eq!(
        simplify_basic(parse_plain_expr("abs(1,200)", &bcfg).unwrap(), &bcfg),
        Expr::int(1200)
    );
    assert_eq!(
        parse_latex_expr("x^{2}_{n+1}", &bcfg).unwrap(),
        parse_latex_expr("x_{n+1}^{2}", &bcfg).unwrap()
    );
    let t_bar = std::time::Instant::now();
    let bar_spam = format!("{}x{}", r"\bar{".repeat(1500), "}".repeat(1500));
    let _ = crate::lexer::tokenize(&bar_spam, &bcfg, false);
    assert!(t_bar.elapsed().as_millis() < 200);
    let tight_align = BudgetConfig { max_ast_nodes: 6, ..bcfg };
    assert!(parse_latex_expr(r"\begin{aligned}x=1\\y=2\end{aligned}", &tight_align).is_err());

    // Round-8 diff regressions:
    // 1. Sqrt threshold scale (`sqrt((100-x)^2)` != `100-x`)
    let sq_100 = parse_latex_expr(r"\sqrt{(100-x)^2}", &bcfg).unwrap();
    let lin_100 = parse_latex_expr("100-x", &bcfg).unwrap();
    assert!(!expr_eq(&sq_100, &lin_100, &vcfg, 0));

    // 2. Subscript product `m\cdot u` must NOT collide with Greek `\mu`
    let sub_mu_prod = parse_latex_expr(r"x^{2}_{m\cdot u}", &bcfg).unwrap();
    let sub_greek_mu = parse_latex_expr(r"x^{2}_{\mu}", &bcfg).unwrap();
    assert_ne!(sub_mu_prod, sub_greek_mu);
    assert!(!expr_eq(&sub_mu_prod, &sub_greek_mu, &vcfg, 0));

    // 3. Live deadline check inside `EvalBudget::is_exhausted()` for limits
    let mut expired_eb = crate::config::EvalBudget::unlimited_steps(100);
    expired_eb.deadline = Some(std::time::Instant::now());
    let lim_const = Expr::Limit {
        var: "x".into(),
        point: Box::new(Expr::int(0)),
        dir: LimitDir::Plus,
        body: Box::new(Expr::int(1)),
    };
    assert_eq!(
        crate::numeric::eval_real_const_budgeted(&lim_const, 64, &mut expired_eb),
        None
    );
    assert!(expired_eb.timed_out);
}
