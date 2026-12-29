//! Configuration structs and safety budgets for parsing, normalization, and verification.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoxedMode {
    All,
    Last,
    None,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NormalizationConfig {
    pub basic_latex: bool,
    pub units: bool,
    pub malformed_operators: bool,
    pub nits: bool,
    pub boxed: BoxedMode,
    pub equations: bool,
}

impl Default for NormalizationConfig {
    fn default() -> Self {
        Self {
            basic_latex: true,
            units: true,
            malformed_operators: true,
            nits: true,
            boxed: BoxedMode::All,
            equations: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LatexExtractionConfig {
    pub try_extract_without_anchor: bool,
    pub boxed_match_priority: i32,
    pub normalization_config: NormalizationConfig,
}

impl Default for LatexExtractionConfig {
    fn default() -> Self {
        Self {
            try_extract_without_anchor: true,
            boxed_match_priority: 50,
            normalization_config: NormalizationConfig::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExprExtractionConfig {
    pub try_extract_without_anchor: bool,
}

impl Default for ExprExtractionConfig {
    fn default() -> Self {
        Self {
            try_extract_without_anchor: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StringExtractionConfig {
    pub strings: Vec<String>,
    pub try_extract_without_anchor: bool,
    pub lowercase: bool,
}

impl Default for StringExtractionConfig {
    fn default() -> Self {
        Self {
            strings: vec!["A".into(), "B".into(), "C".into(), "D".into()],
            try_extract_without_anchor: true,
            lowercase: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtractionTarget {
    Latex(LatexExtractionConfig),
    Expr(ExprExtractionConfig),
    String(StringExtractionConfig),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackMode {
    NoFallback,
    FirstMatch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractionMode {
    FirstMatch,
    AnyMatch,
}

/// Hard safety budgets that guarantee bounded time and memory even on adversarial LLM outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetConfig {
    /// Maximum input byte length scanned by the parser (extraction still scans tail of long CoTs).
    pub max_latex_bytes: usize,
    /// Maximum tokens emitted by the lexer per expression.
    pub max_tokens: usize,
    /// Maximum AST nodes allocated per expression.
    pub max_ast_nodes: usize,
    /// Maximum recursion depth in parser/evaluator/simplifier.
    pub max_depth: usize,
    /// Maximum bit length for exact BigInt / BigRational arithmetic before falling back to floats.
    pub max_bigint_bits: u64,
    /// Maximum rewrite / simplification steps.
    pub max_rewrite_steps: usize,
    /// Maximum factorial argument computed exactly.
    pub max_exact_factorial: u32,
    /// Maximum numerical evaluation work units per request (guards nested sums/integrals/derivatives).
    pub max_eval_steps: usize,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            max_latex_bytes: 16_384,
            max_tokens: 4_096,
            max_ast_nodes: 2_048,
            max_depth: 64,
            max_bigint_bits: 4_096,
            max_rewrite_steps: 2_000,
            max_exact_factorial: 1_000,
            max_eval_steps: 50_000,
        }
    }
}

/// Shared request-level work & deadline budget threaded through numerical evaluation & verification.
#[derive(Debug, Clone)]
pub struct EvalBudget {
    pub steps_left: usize,
    pub deadline: Option<std::time::Instant>,
    pub timed_out: bool,
    pub exhausted: bool,
    /// Set positively when finite-input `f64` arithmetic overflows to `±inf` (distinct from domain errors!).
    pub overflowed: bool,
}

impl EvalBudget {
    pub fn from_config(budget: &BudgetConfig, deadline: Option<std::time::Instant>) -> Self {
        let already_expired = deadline.is_some_and(|dl| std::time::Instant::now() >= dl);
        Self {
            steps_left: if already_expired { 0 } else { budget.max_eval_steps },
            deadline,
            timed_out: already_expired,
            exhausted: already_expired,
            overflowed: false,
        }
    }

    pub fn unlimited_steps(max_steps: usize) -> Self {
        Self {
            steps_left: max_steps,
            deadline: None,
            timed_out: false,
            exhausted: false,
            overflowed: false,
        }
    }

    /// Consume one work unit; returns `false` if work budget or wall-clock deadline is exhausted.
    #[inline]
    pub fn tick(&mut self) -> bool {
        if self.steps_left == 0 {
            self.exhausted = true;
            return false;
        }
        self.steps_left -= 1;
        if (self.steps_left & 0xFF) == 0 {
            if let Some(dl) = self.deadline {
                if std::time::Instant::now() >= dl {
                    self.timed_out = true;
                    self.exhausted = true;
                    self.steps_left = 0;
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    pub fn is_exhausted(&mut self) -> bool {
        self.exhausted || self.is_timed_out()
    }

    #[inline]
    pub fn is_timed_out(&mut self) -> bool {
        if self.timed_out {
            return true;
        }
        if let Some(dl) = self.deadline {
            if std::time::Instant::now() >= dl {
                self.timed_out = true;
                self.steps_left = 0;
                return true;
            }
        }
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyConfig {
    pub float_rounding: i32,
    pub numeric_precision: usize,
    pub strict: bool,
    pub allow_set_relation_comp: bool,
    pub budget: BudgetConfig,
    pub deadline: Option<std::time::Instant>,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            float_rounding: 6,
            numeric_precision: 15,
            strict: true,
            allow_set_relation_comp: false,
            budget: BudgetConfig::default(),
            deadline: None,
        }
    }
}
