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
