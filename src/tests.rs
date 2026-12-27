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
