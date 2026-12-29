//! Compact mathematical AST representing numbers, expressions, matrices, sets, intervals, and relations.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use std::collections::BTreeSet;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MathConst {
    Pi,
    E,
    I,
    EulerGamma,
    Infinity,
    NegInfinity,
    ComplexInfinity, // zoo
    NaN,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FuncKind {
    Sin,
    Cos,
    Tan,
    Cot,
    Sec,
    Csc,
    Asin,
    Acos,
    Atan,
    Acot,
    Asec,
    Acsc,
    Sinh,
    Cosh,
    Tanh,
    Coth,
    Sech,
    Csch,
    Asinh,
    Acosh,
    Atanh,
    Exp,
    Ln,
    Log,   // 1 arg = ln or log10? In latex2sympy2: \log(x) is log10 or ln; \log_b(x) has 2 args (val, base)
    Log10,
    Sqrt,
    Cbrt,
    Abs,
    Floor,
    Ceil,
    Factorial,
    Gamma,
    Binom, // 2 args
    Gcd,
    Lcm,
    Max,
    Min,
    Re,
    Im,
    Arg,
    Conjugate,
    Det,
    Trace,
    Rank,
    Mod,
    Sign,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LimitDir {
    Both,
    Plus,
    Minus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RelOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl RelOp {
    pub fn flip(self) -> Self {
        match self {
            RelOp::Eq => RelOp::Eq,
            RelOp::Ne => RelOp::Ne,
            RelOp::Lt => RelOp::Gt,
            RelOp::Le => RelOp::Ge,
            RelOp::Gt => RelOp::Lt,
            RelOp::Ge => RelOp::Le,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Expr {
    /// Exact arbitrary-precision integer.
    Int(BigInt),
    /// Exact arbitrary-precision rational (always reduced, denom > 0).
    Rational(BigRational),
    /// Floating-point decimal number (retains exact original decimal text for exact rounding).
    Float(f64, String),
    /// Percentage wrapper: represents `inner * (1/100)` while remembering it was written as a percentage,
    /// matching `latex2sympy2_extended`'s `x * UnevaluatedExpr(Rational(1, 100))` semantics.
    Percent(Box<Expr>),
    /// Named mathematical constant.
    Const(MathConst),
    /// Variable or text symbol (e.g. `x`, `a_1`, `Evelyn`, `odd`).
    Symbol(String),
    /// Undefined function call (e.g. `f(x)`, `W(n)`).
    UndefinedFunc { name: String, args: Vec<Expr> },
    /// Unary negation.
    Neg(Box<Expr>),
    /// N-ary addition.
    Add(Vec<Expr>),
    /// N-ary multiplication.
    Mul(Vec<Expr>),
    /// Binary division.
    Div(Box<Expr>, Box<Expr>),
    /// Binary exponentiation `base ^ exp`.
    Pow(Box<Expr>, Box<Expr>),
    /// Built-in mathematical function call.
    Func { kind: FuncKind, args: Vec<Expr> },
    /// Plus-minus operator `a ± b` (expands to FiniteSet `{a+b, a-b}`).
    PlusMinus(Box<Expr>, Box<Expr>),
    /// Symbolic summation `\sum_{var=lower}^{upper} body`.
    Sum {
        var: String,
        lower: Box<Expr>,
        upper: Box<Expr>,
        body: Box<Expr>,
    },
    /// Symbolic product `\prod_{var=lower}^{upper} body`.
    Prod {
        var: String,
        lower: Box<Expr>,
        upper: Box<Expr>,
        body: Box<Expr>,
    },
    /// Symbolic integral `\int_{lower}^{upper} body d var`.
    Integral {
        var: Option<String>,
        lower: Option<Box<Expr>>,
        upper: Option<Box<Expr>>,
        body: Box<Expr>,
    },
    /// Symbolic derivative `d/d(var) body`.
    Derivative {
        var: String,
        order: u32,
        body: Box<Expr>,
    },
    /// Symbolic limit `\lim_{var -> point} body`.
    Limit {
        var: String,
        point: Box<Expr>,
        dir: LimitDir,
        body: Box<Expr>,
    },
    /// Piecewise function `\begin{cases} val_1 & cond_1 \\ val_2 & cond_2 \end{cases}`.
    Piecewise(Vec<(Expr, Option<Expr>)>),
    /// Matrix transpose `A^T`.
    Transpose(Box<Expr>),
    /// 2D matrix stored row-major.
    Matrix {
        rows: usize,
        cols: usize,
        data: Vec<Expr>,
    },
    /// Ordered tuple `(a, b, ...)`.
    Tuple(Vec<Expr>),
    /// Finite set `{a, b, ...}` (preserves insertion order in `_unsorted` for Tuple-FiniteSet comparisons).
    FiniteSet(Vec<Expr>),
    /// Real interval `[a, b]`, `(a, b)`, etc.
    Interval {
        start: Box<Expr>,
        end: Box<Expr>,
        left_open: bool,
        right_open: bool,
    },
    /// Set union `A U B`.
    Union(Vec<Expr>),
    /// Set intersection `A ∩ B`.
    Intersection(Vec<Expr>),
    /// Set difference `A \ B`.
    SetDiff(Box<Expr>, Box<Expr>),
    /// Empty set `∅`.
    EmptySet,
    /// Binary relation `lhs op rhs` (`=`, `!=`, `<`, `<=`, `>`, `>=`).
    Relation {
        op: RelOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    /// Conjunction of relations (e.g. `1 <= |z| <= 3/2` or `x = 1 = 2`).
    And(Vec<Expr>),
}

/// A parsed item returned by `parse()` — either a parsed mathematical expression or a raw fallback string.
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedItem {
    Expr(Expr),
    Str(String),
}

impl PartialEq for Expr {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp_structural(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Expr {}

impl Expr {
    pub fn int(v: i64) -> Self {
        Expr::Int(BigInt::from(v))
    }

    pub fn zero() -> Self {
        Expr::Int(BigInt::zero())
    }

    pub fn one() -> Self {
        Expr::Int(BigInt::from(1))
    }

    pub fn is_zero(&self) -> bool {
        match self {
            Expr::Int(n) => n.is_zero(),
            Expr::Rational(r) => r.is_zero(),
            Expr::Float(f, _) => *f == 0.0,
            _ => false,
        }
    }

    pub fn is_set_like(&self) -> bool {
        matches!(
            self,
            Expr::FiniteSet(_)
                | Expr::Interval { .. }
                | Expr::Union(_)
                | Expr::Intersection(_)
                | Expr::SetDiff(_, _)
                | Expr::EmptySet
        )
    }

    pub fn is_set_or_tuple(&self) -> bool {
        self.is_set_like() || matches!(self, Expr::Tuple(_))
    }

    pub fn is_relation(&self) -> bool {
        match self {
            Expr::Relation { .. } => true,
            Expr::And(items) => !items.is_empty() && items.iter().all(|e| matches!(e, Expr::Relation { .. })),
            _ => false,
        }
    }

    pub fn is_equation(&self) -> bool {
        match self {
            Expr::Relation { op: RelOp::Eq, .. } => true,
            Expr::And(items) => {
                !items.is_empty()
                    && items
                        .iter()
                        .all(|e| matches!(e, Expr::Relation { op: RelOp::Eq, .. }))
            }
            _ => false,
        }
    }

    /// True if the expression consists purely of assignable variable symbols or undefined function calls.
    /// Excludes mathematical constants (`e`, `i`, `pi`), lowercase `Symbol("e")`, and self-ratios (`x/x`)!
    pub fn is_only_symbols(&self) -> bool {
        match self {
            Expr::Symbol(s) => s != "e",
            Expr::UndefinedFunc { args, .. } => {
                args.iter().all(|a| a.is_only_symbols() || matches!(a, Expr::Int(_)))
            }
            Expr::Func {
                kind: FuncKind::Abs,
                args,
            } => args.iter().all(|a| a.is_only_symbols()),
            Expr::Mul(args) => args.iter().all(|a| a.is_only_symbols()),
            Expr::Div(a, b) => a != b && a.is_only_symbols() && b.is_only_symbols(),
            Expr::Tuple(args) | Expr::FiniteSet(args) => {
                !args.is_empty() && args.iter().all(|a| a.is_only_symbols())
            }
            _ => false,
        }
    }

    pub fn is_assignment_relation(&self) -> bool {
        match self {
            Expr::Relation {
                op: RelOp::Eq,
                lhs,
                ..
            } => lhs.is_only_symbols(),
            Expr::And(items) if !items.is_empty() => {
                // Must be a genuine chained equality (`lhs_0 = mid_1 = ... = rhs_k`),
                // NOT a system of independent equations like `x = 1 and y = 2`!
                let first_ok = matches!(
                    &items[0],
                    Expr::Relation { op: RelOp::Eq, lhs, .. } if lhs.is_only_symbols()
                );
                if !first_ok {
                    return false;
                }
                for w in items.windows(2) {
                    match (&w[0], &w[1]) {
                        (
                            Expr::Relation {
                                op: RelOp::Eq,
                                rhs: r0,
                                ..
                            },
                            Expr::Relation {
                                op: RelOp::Eq,
                                lhs: l1,
                                ..
                            },
                        ) if r0 == l1 => {}
                        _ => return false,
                    }
                }
                matches!(items.last(), Some(Expr::Relation { op: RelOp::Eq, .. }))
            }
            _ => false,
        }
    }

    /// True if `self` is a connected equality chain (`a = b = c = ...`).
    pub fn is_connected_eq_chain(&self) -> bool {
        match self {
            Expr::Relation { op: RelOp::Eq, .. } => true,
            Expr::And(items) if !items.is_empty() => {
                if !items
                    .iter()
                    .all(|e| matches!(e, Expr::Relation { op: RelOp::Eq, .. }))
                {
                    return false;
                }
                for w in items.windows(2) {
                    match (&w[0], &w[1]) {
                        (
                            Expr::Relation { rhs: r0, .. },
                            Expr::Relation { lhs: l1, .. },
                        ) if r0 == l1 => {}
                        _ => return false,
                    }
                }
                true
            }
            _ => false,
        }
    }

    /// True if this expression evaluates to a matrix (even if unevaluated like `A^17`, `A^T`, or `A/2`).
    pub fn is_matrix_valued(&self) -> bool {
        match self {
            Expr::Matrix { .. } | Expr::Transpose(_) => true,
            Expr::Neg(a) => a.is_matrix_valued(),
            Expr::Div(a, _) | Expr::Pow(a, _) => a.is_matrix_valued(),
            Expr::Add(v) | Expr::Mul(v) => v.iter().any(|x| x.is_matrix_valued()),
            _ => false,
        }
    }

    /// True if this expression contains any matrix or matrix-valued/matrix-scalar op (`det`, `tr`, `rank`, `^T`).
    pub fn contains_matrix_op(&self) -> bool {
        match self {
            Expr::Matrix { .. } | Expr::Transpose(_) => true,
            Expr::Func {
                kind: FuncKind::Det | FuncKind::Trace | FuncKind::Rank,
                ..
            } => true,
            Expr::Neg(a) | Expr::Percent(a) => a.contains_matrix_op(),
            Expr::Add(v) | Expr::Mul(v) | Expr::Tuple(v) | Expr::FiniteSet(v) | Expr::And(v) => {
                v.iter().any(|x| x.contains_matrix_op())
            }
            Expr::Div(a, b) | Expr::Pow(a, b) | Expr::PlusMinus(a, b) => {
                a.contains_matrix_op() || b.contains_matrix_op()
            }
            Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
                args.iter().any(|x| x.contains_matrix_op())
            }
            _ => false,
        }
    }

    /// Recursively check whether this expression or any subexpression contains NaN or ComplexInfinity (`zoo`).
    pub fn contains_nan_or_zoo(&self) -> bool {
        self.contains_nan_or_zoo_depth(0)
    }

    fn contains_nan_or_zoo_depth(&self, depth: usize) -> bool {
        if depth > 128 {
            return true;
        }
        let d = depth + 1;
        match self {
            Expr::Const(MathConst::NaN | MathConst::ComplexInfinity) => true,
            Expr::Float(f, _) => f.is_nan(),
            Expr::Neg(a) | Expr::Percent(a) | Expr::Transpose(a) => {
                a.contains_nan_or_zoo_depth(d)
            }
            Expr::Add(v)
            | Expr::Mul(v)
            | Expr::Tuple(v)
            | Expr::FiniteSet(v)
            | Expr::Union(v)
            | Expr::Intersection(v)
            | Expr::And(v) => v.iter().any(|x| x.contains_nan_or_zoo_depth(d)),
            Expr::Div(a, b)
            | Expr::Pow(a, b)
            | Expr::PlusMinus(a, b)
            | Expr::SetDiff(a, b) => {
                a.contains_nan_or_zoo_depth(d) || b.contains_nan_or_zoo_depth(d)
            }
            Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
                args.iter().any(|x| x.contains_nan_or_zoo_depth(d))
            }
            Expr::Interval { start, end, .. } => {
                start.contains_nan_or_zoo_depth(d) || end.contains_nan_or_zoo_depth(d)
            }
            Expr::Relation { lhs, rhs, .. } => {
                lhs.contains_nan_or_zoo_depth(d) || rhs.contains_nan_or_zoo_depth(d)
            }
            Expr::Matrix { data, .. } => data.iter().any(|x| x.contains_nan_or_zoo_depth(d)),
            Expr::Sum {
                lower, upper, body, ..
            }
            | Expr::Prod {
                lower, upper, body, ..
            } => {
                lower.contains_nan_or_zoo_depth(d)
                    || upper.contains_nan_or_zoo_depth(d)
                    || body.contains_nan_or_zoo_depth(d)
            }
            Expr::Derivative { body, .. } => body.contains_nan_or_zoo_depth(d),
            Expr::Integral {
                lower, upper, body, ..
            } => {
                lower.as_ref().is_some_and(|l| l.contains_nan_or_zoo_depth(d))
                    || upper.as_ref().is_some_and(|u| u.contains_nan_or_zoo_depth(d))
                    || body.contains_nan_or_zoo_depth(d)
            }
            Expr::Limit { point, body, .. } => {
                point.contains_nan_or_zoo_depth(d) || body.contains_nan_or_zoo_depth(d)
            }
            Expr::Piecewise(branches) => branches.iter().any(|(v, c)| {
                v.contains_nan_or_zoo_depth(d)
                    || c.as_ref().is_some_and(|x| x.contains_nan_or_zoo_depth(d))
            }),
            _ => false,
        }
    }

    /// Count AST nodes up to `cap` (used to prevent exponential symbolic matrix blowups).
    pub fn node_count_capped(&self, cap: usize) -> usize {
        let mut count = 0usize;
        self.count_nodes_inner(&mut count, cap, 0);
        count
    }

    fn count_nodes_inner(&self, count: &mut usize, cap: usize, depth: usize) {
        if *count >= cap || depth > 128 {
            *count = cap;
            return;
        }
        *count += 1;
        let d = depth + 1;
        match self {
            Expr::Neg(a) | Expr::Percent(a) | Expr::Transpose(a) => {
                a.count_nodes_inner(count, cap, d);
            }
            Expr::Add(v)
            | Expr::Mul(v)
            | Expr::Tuple(v)
            | Expr::FiniteSet(v)
            | Expr::Union(v)
            | Expr::Intersection(v)
            | Expr::And(v) => {
                for x in v {
                    x.count_nodes_inner(count, cap, d);
                    if *count >= cap {
                        return;
                    }
                }
            }
            Expr::Div(a, b)
            | Expr::Pow(a, b)
            | Expr::PlusMinus(a, b)
            | Expr::SetDiff(a, b) => {
                a.count_nodes_inner(count, cap, d);
                b.count_nodes_inner(count, cap, d);
            }
            Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
                for x in args {
                    x.count_nodes_inner(count, cap, d);
                }
            }
            Expr::Interval { start, end, .. } => {
                start.count_nodes_inner(count, cap, d);
                end.count_nodes_inner(count, cap, d);
            }
            Expr::Relation { lhs, rhs, .. } => {
                lhs.count_nodes_inner(count, cap, d);
                rhs.count_nodes_inner(count, cap, d);
            }
            Expr::Matrix { data, .. } => {
                for x in data {
                    x.count_nodes_inner(count, cap, d);
                    if *count >= cap {
                        return;
                    }
                }
            }
            Expr::Sum {
                lower, upper, body, ..
            }
            | Expr::Prod {
                lower, upper, body, ..
            } => {
                lower.count_nodes_inner(count, cap, d);
                upper.count_nodes_inner(count, cap, d);
                body.count_nodes_inner(count, cap, d);
            }
            Expr::Derivative { body, .. } => body.count_nodes_inner(count, cap, d),
            Expr::Integral {
                lower, upper, body, ..
            } => {
                if let Some(l) = lower {
                    l.count_nodes_inner(count, cap, d);
                }
                if let Some(u) = upper {
                    u.count_nodes_inner(count, cap, d);
                }
                body.count_nodes_inner(count, cap, d);
            }
            Expr::Limit { point, body, .. } => {
                point.count_nodes_inner(count, cap, d);
                body.count_nodes_inner(count, cap, d);
            }
            Expr::Piecewise(branches) => {
                for (v, c) in branches {
                    v.count_nodes_inner(count, cap, d);
                    if let Some(cond) = c {
                        cond.count_nodes_inner(count, cap, d);
                    }
                }
            }
            _ => {}
        }
    }

    /// True if the expression or any subexpression contains `Infinity` or `NegInfinity` (P0-09).
    pub fn contains_infinity(&self) -> bool {
        self.contains_infinity_depth(0)
    }

    fn contains_infinity_depth(&self, depth: usize) -> bool {
        if depth > 128 {
            return false;
        }
        let d = depth + 1;
        match self {
            Expr::Const(MathConst::Infinity | MathConst::NegInfinity) => true,
            Expr::Neg(a) | Expr::Percent(a) | Expr::Transpose(a) => a.contains_infinity_depth(d),
            Expr::Add(v)
            | Expr::Mul(v)
            | Expr::Tuple(v)
            | Expr::FiniteSet(v)
            | Expr::Union(v)
            | Expr::Intersection(v)
            | Expr::And(v) => v.iter().any(|x| x.contains_infinity_depth(d)),
            Expr::Div(a, b) | Expr::Pow(a, b) | Expr::PlusMinus(a, b) | Expr::SetDiff(a, b) => {
                a.contains_infinity_depth(d) || b.contains_infinity_depth(d)
            }
            Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
                args.iter().any(|x| x.contains_infinity_depth(d))
            }
            Expr::Matrix { data, .. } => data.iter().any(|x| x.contains_infinity_depth(d)),
            _ => false,
        }
    }

    /// True if the expression contains a `Limit` anywhere (may be finite OR infinite — never fold `0 * lim` to 0 or NaN!).
    pub fn contains_limit_node(&self) -> bool {
        self.contains_limit_depth(0)
    }

    fn contains_limit_depth(&self, depth: usize) -> bool {
        if depth > 128 {
            return false;
        }
        let d = depth + 1;
        match self {
            Expr::Limit { .. } => true,
            Expr::Neg(a) | Expr::Percent(a) | Expr::Transpose(a) => a.contains_limit_depth(d),
            Expr::Add(v)
            | Expr::Mul(v)
            | Expr::Tuple(v)
            | Expr::FiniteSet(v)
            | Expr::Union(v)
            | Expr::Intersection(v)
            | Expr::And(v) => v.iter().any(|x| x.contains_limit_depth(d)),
            Expr::Div(a, b) | Expr::Pow(a, b) | Expr::PlusMinus(a, b) | Expr::SetDiff(a, b) => {
                a.contains_limit_depth(d) || b.contains_limit_depth(d)
            }
            Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
                args.iter().any(|x| x.contains_limit_depth(d))
            }
            Expr::Sum {
                lower, upper, body, ..
            }
            | Expr::Prod {
                lower, upper, body, ..
            } => {
                lower.contains_limit_depth(d)
                    || upper.contains_limit_depth(d)
                    || body.contains_limit_depth(d)
            }
            Expr::Integral {
                lower, upper, body, ..
            } => {
                lower.as_deref().is_some_and(|e| e.contains_limit_depth(d))
                    || upper.as_deref().is_some_and(|e| e.contains_limit_depth(d))
                    || body.contains_limit_depth(d)
            }
            Expr::Derivative { body, .. } => body.contains_limit_depth(d),
            Expr::Matrix { data, .. } => data.iter().any(|x| x.contains_limit_depth(d)),
            _ => false,
        }
    }

    /// True if the expression contains any `Expr::Float` literal anywhere in its tree.
    pub fn contains_float(&self) -> bool {
        match self {
            Expr::Float(_, _) => true,
            Expr::Neg(a) | Expr::Percent(a) | Expr::Transpose(a) => a.contains_float(),
            Expr::Add(v) | Expr::Mul(v) | Expr::Tuple(v) | Expr::FiniteSet(v) | Expr::And(v) => {
                v.iter().any(|x| x.contains_float())
            }
            Expr::Div(a, b) | Expr::Pow(a, b) | Expr::PlusMinus(a, b) => {
                a.contains_float() || b.contains_float()
            }
            Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
                args.iter().any(|x| x.contains_float())
            }
            _ => false,
        }
    }

    /// Collect canonical representations of all `UndefinedFunc` applications (including arguments)
    /// across EVERY AST variant so `f(x)` != `f(-x)` and `f(x)` != `g(x)`.
    pub fn undefined_func_apps(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.collect_undef_funcs(&mut out, true, 0);
        out
    }

    /// Collect names of all `UndefinedFunc` calls appearing in this expression (complete traversal).
    pub fn undefined_func_names(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.collect_undef_funcs(&mut out, false, 0);
        out
    }

    /// Iterative unambiguous structural encoding (variant tags + arity + children, no recursion or
    /// `#MAXDEPTH` truncation!) so distinct deep argument trees never collide.
    pub fn structural_id(&self) -> String {
        use std::fmt::Write;
        enum Frame<'a> {
            Node(&'a Expr),
            Lit(&'static str),
        }
        let mut out = String::new();
        let mut stack: Vec<Frame<'_>> = vec![Frame::Node(self)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Lit(s) => out.push_str(s),
                Frame::Node(e) => match e {
                    Expr::Int(n) => {
                        let _ = write!(out, "I({})", n);
                    }
                    Expr::Rational(r) => {
                        let _ = write!(out, "R({}/{})", r.numer(), r.denom());
                    }
                    Expr::Float(_, s) => {
                        let _ = write!(out, "F({}:{})", s.len(), s);
                    }
                    Expr::Const(c) => {
                        let _ = write!(out, "C({:?})", c);
                    }
                    Expr::Symbol(s) => {
                        let _ = write!(out, "S({}:{})", s.len(), s);
                    }
                    Expr::Neg(a) => {
                        out.push_str("Neg(");
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(a));
                    }
                    Expr::Percent(a) => {
                        out.push_str("Pct(");
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(a));
                    }
                    Expr::Transpose(a) => {
                        out.push_str("Tr(");
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(a));
                    }
                    Expr::Div(a, b) => {
                        out.push_str("Div(");
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(b));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(a));
                    }
                    Expr::Pow(a, b) => {
                        out.push_str("Pow(");
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(b));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(a));
                    }
                    Expr::PlusMinus(a, b) => {
                        out.push_str("PM(");
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(b));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(a));
                    }
                    Expr::SetDiff(a, b) => {
                        out.push_str("SD(");
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(b));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(a));
                    }
                    Expr::Add(v) => {
                        let _ = write!(out, "Add[{}](", v.len());
                        stack.push(Frame::Lit(")"));
                        for x in v.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            stack.push(Frame::Node(x));
                        }
                    }
                    Expr::Mul(v) => {
                        let _ = write!(out, "Mul[{}](", v.len());
                        stack.push(Frame::Lit(")"));
                        for x in v.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            stack.push(Frame::Node(x));
                        }
                    }
                    Expr::Tuple(v) => {
                        let _ = write!(out, "Tup[{}](", v.len());
                        stack.push(Frame::Lit(")"));
                        for x in v.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            stack.push(Frame::Node(x));
                        }
                    }
                    Expr::FiniteSet(v) => {
                        let _ = write!(out, "Set[{}](", v.len());
                        stack.push(Frame::Lit(")"));
                        for x in v.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            stack.push(Frame::Node(x));
                        }
                    }
                    Expr::Union(v) => {
                        let _ = write!(out, "Uni[{}](", v.len());
                        stack.push(Frame::Lit(")"));
                        for x in v.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            stack.push(Frame::Node(x));
                        }
                    }
                    Expr::Intersection(v) => {
                        let _ = write!(out, "Int[{}](", v.len());
                        stack.push(Frame::Lit(")"));
                        for x in v.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            stack.push(Frame::Node(x));
                        }
                    }
                    Expr::And(v) => {
                        let _ = write!(out, "And[{}](", v.len());
                        stack.push(Frame::Lit(")"));
                        for x in v.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            stack.push(Frame::Node(x));
                        }
                    }
                    Expr::EmptySet => out.push_str("Empty"),
                    Expr::Interval {
                        start,
                        end,
                        left_open,
                        right_open,
                    } => {
                        let _ = write!(out, "Iv({},{},", *left_open as u8, *right_open as u8);
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(end));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(start));
                    }
                    Expr::Relation { op, lhs, rhs } => {
                        let _ = write!(out, "Rel({:?},", op);
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(rhs));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(lhs));
                    }
                    Expr::Func { kind, args } => {
                        let _ = write!(out, "Fn({:?}[{}],", kind, args.len());
                        stack.push(Frame::Lit(")"));
                        for a in args.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            stack.push(Frame::Node(a));
                        }
                    }
                    Expr::UndefinedFunc { name, args } => {
                        let _ = write!(out, "UF({}:{}[{}],", name.len(), name, args.len());
                        stack.push(Frame::Lit(")"));
                        for a in args.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            stack.push(Frame::Node(a));
                        }
                    }
                    Expr::Matrix { rows, cols, data } => {
                        let _ = write!(out, "Mat({}x{},", rows, cols);
                        stack.push(Frame::Lit(")"));
                        for x in data.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            stack.push(Frame::Node(x));
                        }
                    }
                    Expr::Piecewise(branches) => {
                        let _ = write!(out, "PW[{}](", branches.len());
                        stack.push(Frame::Lit(")"));
                        for (v, c) in branches.iter().rev() {
                            stack.push(Frame::Lit(";"));
                            if let Some(cond) = c {
                                stack.push(Frame::Node(cond));
                            } else {
                                stack.push(Frame::Lit("_"));
                            }
                            stack.push(Frame::Lit(":"));
                            stack.push(Frame::Node(v));
                        }
                    }
                    Expr::Sum {
                        var,
                        lower,
                        upper,
                        body,
                    } => {
                        let _ = write!(out, "Sum({}:{},", var.len(), var);
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(body));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(upper));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(lower));
                    }
                    Expr::Prod {
                        var,
                        lower,
                        upper,
                        body,
                    } => {
                        let _ = write!(out, "Prod({}:{},", var.len(), var);
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(body));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(upper));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(lower));
                    }
                    Expr::Derivative { var, order, body } => {
                        let _ = write!(out, "Der({}:{},{},", var.len(), var, order);
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(body));
                    }
                    Expr::Integral {
                        var,
                        lower,
                        upper,
                        body,
                    } => {
                        let _ = write!(out, "Intg({:?},", var);
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(body));
                        stack.push(Frame::Lit(","));
                        if let Some(u) = upper {
                            stack.push(Frame::Node(u));
                        }
                        stack.push(Frame::Lit(","));
                        if let Some(l) = lower {
                            stack.push(Frame::Node(l));
                        }
                    }
                    Expr::Limit {
                        var,
                        point,
                        dir,
                        body,
                    } => {
                        let _ = write!(out, "Lim({}:{},{:?},", var.len(), var, dir);
                        stack.push(Frame::Lit(")"));
                        stack.push(Frame::Node(body));
                        stack.push(Frame::Lit(","));
                        stack.push(Frame::Node(point));
                    }
                },
            }
        }
        out
    }

    fn collect_undef_funcs(&self, out: &mut BTreeSet<String>, full_app: bool, depth: usize) {
        if depth > 128 {
            return;
        }
        let d = depth + 1;
        match self {
            Expr::UndefinedFunc { name, args } => {
                if full_app {
                    out.insert(self.structural_id());
                } else {
                    out.insert(name.clone());
                }
                for a in args {
                    a.collect_undef_funcs(out, full_app, d);
                }
            }
            Expr::Neg(a) | Expr::Percent(a) | Expr::Transpose(a) => {
                a.collect_undef_funcs(out, full_app, d)
            }
            Expr::Add(v)
            | Expr::Mul(v)
            | Expr::Tuple(v)
            | Expr::FiniteSet(v)
            | Expr::Union(v)
            | Expr::Intersection(v)
            | Expr::And(v) => {
                for x in v {
                    x.collect_undef_funcs(out, full_app, d);
                }
            }
            Expr::Div(a, b) | Expr::Pow(a, b) | Expr::PlusMinus(a, b) | Expr::SetDiff(a, b) => {
                a.collect_undef_funcs(out, full_app, d);
                b.collect_undef_funcs(out, full_app, d);
            }
            Expr::Relation { lhs, rhs, .. } => {
                lhs.collect_undef_funcs(out, full_app, d);
                rhs.collect_undef_funcs(out, full_app, d);
            }
            Expr::Interval { start, end, .. } => {
                start.collect_undef_funcs(out, full_app, d);
                end.collect_undef_funcs(out, full_app, d);
            }
            Expr::Matrix { data, .. } => {
                for x in data {
                    x.collect_undef_funcs(out, full_app, d);
                }
            }
            Expr::Piecewise(branches) => {
                for (v, c) in branches {
                    v.collect_undef_funcs(out, full_app, d);
                    if let Some(cond) = c {
                        cond.collect_undef_funcs(out, full_app, d);
                    }
                }
            }
            Expr::Sum {
                lower, upper, body, ..
            }
            | Expr::Prod {
                lower, upper, body, ..
            } => {
                lower.collect_undef_funcs(out, full_app, d);
                upper.collect_undef_funcs(out, full_app, d);
                body.collect_undef_funcs(out, full_app, d);
            }
            Expr::Integral {
                lower, upper, body, ..
            } => {
                if let Some(l) = lower {
                    l.collect_undef_funcs(out, full_app, d);
                }
                if let Some(u) = upper {
                    u.collect_undef_funcs(out, full_app, d);
                }
                body.collect_undef_funcs(out, full_app, d);
            }
            Expr::Derivative { body, .. } => body.collect_undef_funcs(out, full_app, d),
            Expr::Limit { point, body, .. } => {
                point.collect_undef_funcs(out, full_app, d);
                body.collect_undef_funcs(out, full_app, d);
            }
            Expr::Func { args, .. } => {
                for a in args {
                    a.collect_undef_funcs(out, full_app, d);
                }
            }
            _ => {}
        }
    }

    /// Zero-allocation deterministic total structural ordering for sorting commutative `Add`/`Mul` terms.
    pub fn cmp_structural(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        fn tag(e: &Expr) -> u8 {
            match e {
                Expr::Int(_) => 0,
                Expr::Rational(_) => 1,
                Expr::Float(_, _) => 2,
                Expr::Percent(_) => 3,
                Expr::Const(_) => 4,
                Expr::Symbol(_) => 5,
                Expr::UndefinedFunc { .. } => 6,
                Expr::Neg(_) => 7,
                Expr::Add(_) => 8,
                Expr::Mul(_) => 9,
                Expr::Div(_, _) => 10,
                Expr::Pow(_, _) => 11,
                Expr::Func { .. } => 12,
                Expr::PlusMinus(_, _) => 13,
                Expr::Sum { .. } => 14,
                Expr::Prod { .. } => 15,
                Expr::Integral { .. } => 16,
                Expr::Derivative { .. } => 17,
                Expr::Limit { .. } => 18,
                Expr::Piecewise(_) => 19,
                Expr::Transpose(_) => 20,
                Expr::Matrix { .. } => 21,
                Expr::Tuple(_) => 22,
                Expr::FiniteSet(_) => 23,
                Expr::Interval { .. } => 24,
                Expr::Union(_) => 25,
                Expr::Intersection(_) => 26,
                Expr::SetDiff(_, _) => 27,
                Expr::EmptySet => 28,
                Expr::Relation { .. } => 29,
                Expr::And(_) => 30,
            }
        }
        fn cmp_slice(a: &[Expr], b: &[Expr]) -> Ordering {
            a.len().cmp(&b.len()).then_with(|| {
                for (x, y) in a.iter().zip(b.iter()) {
                    let c = x.cmp_structural(y);
                    if c != Ordering::Equal {
                        return c;
                    }
                }
                Ordering::Equal
            })
        }
        fn cmp_opt(a: Option<&Expr>, b: Option<&Expr>) -> Ordering {
            match (a, b) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Less,
                (Some(_), None) => Ordering::Greater,
                (Some(x), Some(y)) => x.cmp_structural(y),
            }
        }

        let ta = tag(self);
        let tb = tag(other);
        if ta != tb {
            return ta.cmp(&tb);
        }
        match (self, other) {
            (Expr::Int(a), Expr::Int(b)) => a.cmp(b),
            (Expr::Rational(a), Expr::Rational(b)) => a.cmp(b),
            (Expr::Float(fa, sa), Expr::Float(fb, sb)) => fa.total_cmp(fb).then_with(|| sa.cmp(sb)),
            (Expr::Percent(a), Expr::Percent(b))
            | (Expr::Neg(a), Expr::Neg(b))
            | (Expr::Transpose(a), Expr::Transpose(b)) => a.cmp_structural(b),
            (Expr::Const(a), Expr::Const(b)) => a.cmp(b),
            (Expr::Symbol(a), Expr::Symbol(b)) => a.cmp(b),
            (
                Expr::UndefinedFunc { name: n1, args: a1 },
                Expr::UndefinedFunc { name: n2, args: a2 },
            ) => n1.cmp(n2).then_with(|| cmp_slice(a1, a2)),
            (Expr::Add(a), Expr::Add(b))
            | (Expr::Mul(a), Expr::Mul(b))
            | (Expr::Tuple(a), Expr::Tuple(b))
            | (Expr::FiniteSet(a), Expr::FiniteSet(b))
            | (Expr::Union(a), Expr::Union(b))
            | (Expr::Intersection(a), Expr::Intersection(b))
            | (Expr::And(a), Expr::And(b)) => cmp_slice(a, b),
            (Expr::Div(a1, b1), Expr::Div(a2, b2))
            | (Expr::Pow(a1, b1), Expr::Pow(a2, b2))
            | (Expr::PlusMinus(a1, b1), Expr::PlusMinus(a2, b2))
            | (Expr::SetDiff(a1, b1), Expr::SetDiff(a2, b2)) => {
                a1.cmp_structural(a2).then_with(|| b1.cmp_structural(b2))
            }
            (Expr::Func { kind: k1, args: a1 }, Expr::Func { kind: k2, args: a2 }) => {
                k1.cmp(k2).then_with(|| cmp_slice(a1, a2))
            }
            (
                Expr::Sum {
                    var: v1,
                    lower: l1,
                    upper: u1,
                    body: b1,
                },
                Expr::Sum {
                    var: v2,
                    lower: l2,
                    upper: u2,
                    body: b2,
                },
            )
            | (
                Expr::Prod {
                    var: v1,
                    lower: l1,
                    upper: u1,
                    body: b1,
                },
                Expr::Prod {
                    var: v2,
                    lower: l2,
                    upper: u2,
                    body: b2,
                },
            ) => v1
                .cmp(v2)
                .then_with(|| l1.cmp_structural(l2))
                .then_with(|| u1.cmp_structural(u2))
                .then_with(|| b1.cmp_structural(b2)),
            (
                Expr::Integral {
                    var: v1,
                    lower: l1,
                    upper: u1,
                    body: b1,
                },
                Expr::Integral {
                    var: v2,
                    lower: l2,
                    upper: u2,
                    body: b2,
                },
            ) => v1
                .cmp(v2)
                .then_with(|| cmp_opt(l1.as_deref(), l2.as_deref()))
                .then_with(|| cmp_opt(u1.as_deref(), u2.as_deref()))
                .then_with(|| b1.cmp_structural(b2)),
            (
                Expr::Derivative {
                    var: v1,
                    order: o1,
                    body: b1,
                },
                Expr::Derivative {
                    var: v2,
                    order: o2,
                    body: b2,
                },
            ) => v1
                .cmp(v2)
                .then_with(|| o1.cmp(o2))
                .then_with(|| b1.cmp_structural(b2)),
            (
                Expr::Limit {
                    var: v1,
                    point: p1,
                    dir: d1,
                    body: b1,
                },
                Expr::Limit {
                    var: v2,
                    point: p2,
                    dir: d2,
                    body: b2,
                },
            ) => v1
                .cmp(v2)
                .then_with(|| d1.cmp(d2))
                .then_with(|| p1.cmp_structural(p2))
                .then_with(|| b1.cmp_structural(b2)),
            (Expr::Piecewise(a), Expr::Piecewise(b)) => a.len().cmp(&b.len()).then_with(|| {
                for ((v1, c1), (v2, c2)) in a.iter().zip(b.iter()) {
                    let ord = v1
                        .cmp_structural(v2)
                        .then_with(|| cmp_opt(c1.as_ref(), c2.as_ref()));
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                Ordering::Equal
            }),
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
            ) => r1
                .cmp(r2)
                .then_with(|| c1.cmp(c2))
                .then_with(|| cmp_slice(d1, d2)),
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
            ) => lo1
                .cmp(lo2)
                .then_with(|| ro1.cmp(ro2))
                .then_with(|| s1.cmp_structural(s2))
                .then_with(|| e1.cmp_structural(e2)),
            (
                Expr::Relation {
                    op: o1,
                    lhs: l1,
                    rhs: r1,
                },
                Expr::Relation {
                    op: o2,
                    lhs: l2,
                    rhs: r2,
                },
            ) => o1
                .cmp(o2)
                .then_with(|| l1.cmp_structural(l2))
                .then_with(|| r1.cmp_structural(r2)),
            (Expr::EmptySet, Expr::EmptySet) => Ordering::Equal,
            _ => Ordering::Equal,
        }
    }

    /// True if the expression contains discontinuous step functions (`floor`, `ceil`, `sign`, `mod`)
    /// whose argument actually depends on `var` (including inside sum/prod/integral bounds and limit points!).
    pub fn contains_discontinuous_step_of(&self, var: &str) -> bool {
        match self {
            Expr::Func {
                kind: FuncKind::Floor | FuncKind::Ceil | FuncKind::Sign | FuncKind::Mod,
                args,
            } => args.iter().any(|a| a.free_symbols().contains(var)),
            Expr::Neg(a) | Expr::Percent(a) | Expr::Transpose(a) => {
                a.contains_discontinuous_step_of(var)
            }
            Expr::Add(v)
            | Expr::Mul(v)
            | Expr::Tuple(v)
            | Expr::FiniteSet(v)
            | Expr::And(v) => v.iter().any(|x| x.contains_discontinuous_step_of(var)),
            Expr::Div(a, b) | Expr::Pow(a, b) | Expr::PlusMinus(a, b) => {
                a.contains_discontinuous_step_of(var) || b.contains_discontinuous_step_of(var)
            }
            Expr::Func { args, .. } | Expr::UndefinedFunc { args, .. } => {
                args.iter().any(|x| x.contains_discontinuous_step_of(var))
            }
            Expr::Derivative { body, .. } => body.contains_discontinuous_step_of(var),
            Expr::Integral {
                var: bv,
                lower,
                upper,
                body,
            } => {
                lower
                    .as_deref()
                    .is_some_and(|e| e.contains_discontinuous_step_of(var))
                    || upper
                        .as_deref()
                        .is_some_and(|e| e.contains_discontinuous_step_of(var))
                    || (bv.as_deref() != Some(var) && body.contains_discontinuous_step_of(var))
            }
            Expr::Sum {
                var: bv,
                lower,
                upper,
                body,
            }
            | Expr::Prod {
                var: bv,
                lower,
                upper,
                body,
            } => {
                lower.contains_discontinuous_step_of(var)
                    || upper.contains_discontinuous_step_of(var)
                    || (bv != var && body.contains_discontinuous_step_of(var))
            }
            Expr::Limit {
                var: bv,
                point,
                body,
                ..
            } => {
                point.contains_discontinuous_step_of(var)
                    || (bv != var && body.contains_discontinuous_step_of(var))
            }
            _ => false,
        }
    }

    /// Resolve the integration variable consistently across free-symbol collection,
    /// substitution, differentiation, and numerical integration.
    pub fn resolved_integral_var(var: &Option<String>, body: &Expr) -> Option<String> {
        if let Some(v) = var {
            return Some(v.clone());
        }
        let free = body.free_symbols();
        if free.contains("x") {
            Some("x".to_string())
        } else if free.len() == 1 {
            free.into_iter().next()
        } else {
            None
        }
    }

    /// Collect all free variable names (excluding bound sum/prod/integral/limit variables).
    pub fn free_symbols(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.collect_free_symbols(&mut out, &BTreeSet::new());
        out
    }

    fn collect_free_symbols(&self, out: &mut BTreeSet<String>, bound: &BTreeSet<String>) {
        match self {
            Expr::Symbol(s) => {
                if !bound.contains(s) {
                    out.insert(s.clone());
                }
            }
            Expr::UndefinedFunc { args, .. } => {
                for a in args {
                    a.collect_free_symbols(out, bound);
                }
            }
            Expr::Neg(a) | Expr::Percent(a) => a.collect_free_symbols(out, bound),
            Expr::Add(v)
            | Expr::Mul(v)
            | Expr::Tuple(v)
            | Expr::FiniteSet(v)
            | Expr::Union(v)
            | Expr::Intersection(v)
            | Expr::And(v) => {
                for a in v {
                    a.collect_free_symbols(out, bound);
                }
            }
            Expr::Func { args, .. } => {
                for a in args {
                    a.collect_free_symbols(out, bound);
                }
            }
            Expr::Div(a, b)
            | Expr::Pow(a, b)
            | Expr::PlusMinus(a, b)
            | Expr::SetDiff(a, b) => {
                a.collect_free_symbols(out, bound);
                b.collect_free_symbols(out, bound);
            }
            Expr::Relation { lhs, rhs, .. } => {
                lhs.collect_free_symbols(out, bound);
                rhs.collect_free_symbols(out, bound);
            }
            Expr::Interval { start, end, .. } => {
                start.collect_free_symbols(out, bound);
                end.collect_free_symbols(out, bound);
            }
            Expr::Matrix { data, .. } => {
                for a in data {
                    a.collect_free_symbols(out, bound);
                }
            }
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
                lower.collect_free_symbols(out, bound);
                upper.collect_free_symbols(out, bound);
                let mut inner = bound.clone();
                inner.insert(var.clone());
                body.collect_free_symbols(out, &inner);
            }
            Expr::Integral {
                var,
                lower,
                upper,
                body,
            } => {
                if let Some(l) = lower {
                    l.collect_free_symbols(out, bound);
                }
                if let Some(u) = upper {
                    u.collect_free_symbols(out, bound);
                }
                // Single-pass bottom-up resolution (O(n), never O(2^n) on nested implicit integrals!)
                let mut body_free = BTreeSet::new();
                body.collect_free_symbols(&mut body_free, bound);
                let resolved = if let Some(v) = var {
                    Some(v.clone())
                } else if body_free.contains("x") {
                    Some("x".to_string())
                } else if body_free.len() == 1 {
                    body_free.iter().next().cloned()
                } else {
                    None
                };
                if let Some(v) = resolved {
                    body_free.remove(&v);
                }
                out.extend(body_free);
            }
            Expr::Derivative { var, body, .. } => {
                body.collect_free_symbols(out, bound);
                if !bound.contains(var) {
                    out.insert(var.clone());
                }
            }
            Expr::Limit { var, point, body, .. } => {
                point.collect_free_symbols(out, bound);
                let mut inner = bound.clone();
                inner.insert(var.clone());
                body.collect_free_symbols(out, &inner);
            }
            Expr::Piecewise(branches) => {
                for (val, cond) in branches {
                    val.collect_free_symbols(out, bound);
                    if let Some(c) = cond {
                        c.collect_free_symbols(out, bound);
                    }
                }
            }
            Expr::Transpose(m) => m.collect_free_symbols(out, bound),
            Expr::Int(_)
            | Expr::Rational(_)
            | Expr::Float(_, _)
            | Expr::Const(_)
            | Expr::EmptySet => {}
        }
    }

    /// Substitute symbol names according to `map`.
    pub fn substitute_symbols(&self, map: &std::collections::HashMap<String, String>) -> Expr {
        match self {
            Expr::Symbol(s) => Expr::Symbol(map.get(s).cloned().unwrap_or_else(|| s.clone())),
            Expr::UndefinedFunc { name, args } => Expr::UndefinedFunc {
                name: name.clone(),
                args: args.iter().map(|a| a.substitute_symbols(map)).collect(),
            },
            Expr::Neg(a) => Expr::Neg(Box::new(a.substitute_symbols(map))),
            Expr::Percent(a) => Expr::Percent(Box::new(a.substitute_symbols(map))),
            Expr::Add(v) => Expr::Add(v.iter().map(|a| a.substitute_symbols(map)).collect()),
            Expr::Mul(v) => Expr::Mul(v.iter().map(|a| a.substitute_symbols(map)).collect()),
            Expr::Div(a, b) => Expr::Div(
                Box::new(a.substitute_symbols(map)),
                Box::new(b.substitute_symbols(map)),
            ),
            Expr::Pow(a, b) => Expr::Pow(
                Box::new(a.substitute_symbols(map)),
                Box::new(b.substitute_symbols(map)),
            ),
            Expr::PlusMinus(a, b) => Expr::PlusMinus(
                Box::new(a.substitute_symbols(map)),
                Box::new(b.substitute_symbols(map)),
            ),
            Expr::Func { kind, args } => Expr::Func {
                kind: *kind,
                args: args.iter().map(|a| a.substitute_symbols(map)).collect(),
            },
            Expr::Matrix { rows, cols, data } => Expr::Matrix {
                rows: *rows,
                cols: *cols,
                data: data.iter().map(|a| a.substitute_symbols(map)).collect(),
            },
            Expr::Tuple(v) => Expr::Tuple(v.iter().map(|a| a.substitute_symbols(map)).collect()),
            Expr::FiniteSet(v) => {
                Expr::FiniteSet(v.iter().map(|a| a.substitute_symbols(map)).collect())
            }
            Expr::Interval {
                start,
                end,
                left_open,
                right_open,
            } => Expr::Interval {
                start: Box::new(start.substitute_symbols(map)),
                end: Box::new(end.substitute_symbols(map)),
                left_open: *left_open,
                right_open: *right_open,
            },
            Expr::Union(v) => Expr::Union(v.iter().map(|a| a.substitute_symbols(map)).collect()),
            Expr::Intersection(v) => {
                Expr::Intersection(v.iter().map(|a| a.substitute_symbols(map)).collect())
            }
            Expr::SetDiff(a, b) => Expr::SetDiff(
                Box::new(a.substitute_symbols(map)),
                Box::new(b.substitute_symbols(map)),
            ),
            Expr::Relation { op, lhs, rhs } => Expr::Relation {
                op: *op,
                lhs: Box::new(lhs.substitute_symbols(map)),
                rhs: Box::new(rhs.substitute_symbols(map)),
            },
            Expr::And(v) => Expr::And(v.iter().map(|a| a.substitute_symbols(map)).collect()),
            Expr::Sum {
                var,
                lower,
                upper,
                body,
            } => {
                let (new_var, inner) = capture_avoiding_binder(var, map, body);
                Expr::Sum {
                    var: new_var,
                    lower: Box::new(lower.substitute_symbols(map)),
                    upper: Box::new(upper.substitute_symbols(map)),
                    body: Box::new(body.substitute_symbols(&inner)),
                }
            }
            Expr::Prod {
                var,
                lower,
                upper,
                body,
            } => {
                let (new_var, inner) = capture_avoiding_binder(var, map, body);
                Expr::Prod {
                    var: new_var,
                    lower: Box::new(lower.substitute_symbols(map)),
                    upper: Box::new(upper.substitute_symbols(map)),
                    body: Box::new(body.substitute_symbols(&inner)),
                }
            }
            Expr::Integral {
                var,
                lower,
                upper,
                body,
            } => {
                let (new_var, inner) = match Expr::resolved_integral_var(var, body) {
                    Some(v) => {
                        let (nv, m) = capture_avoiding_binder(&v, map, body);
                        (Some(nv), m)
                    }
                    None => {
                        // Ambiguous implicit integral (e.g. `I(a+b)`): materialize an unused fresh binder
                        // if renaming would introduce `"x"`, preventing silent variable capture!
                        if map.values().any(|v| v == "x") {
                            let mut fresh = "__implicit_int_var".to_string();
                            while map.values().any(|v| v == &fresh) {
                                fresh.push('_');
                            }
                            (Some(fresh), map.clone())
                        } else {
                            (None, map.clone())
                        }
                    }
                };
                Expr::Integral {
                    var: new_var,
                    lower: lower.as_ref().map(|l| Box::new(l.substitute_symbols(map))),
                    upper: upper.as_ref().map(|u| Box::new(u.substitute_symbols(map))),
                    body: Box::new(body.substitute_symbols(&inner)),
                }
            }
            Expr::Derivative { var, order, body } => Expr::Derivative {
                var: map.get(var).cloned().unwrap_or_else(|| var.clone()),
                order: *order,
                body: Box::new(body.substitute_symbols(map)),
            },
            Expr::Limit {
                var,
                point,
                dir,
                body,
            } => {
                let (new_var, inner) = capture_avoiding_binder(var, map, body);
                Expr::Limit {
                    var: new_var,
                    point: Box::new(point.substitute_symbols(map)),
                    dir: *dir,
                    body: Box::new(body.substitute_symbols(&inner)),
                }
            }
            Expr::Piecewise(branches) => Expr::Piecewise(
                branches
                    .iter()
                    .map(|(v, c)| {
                        (
                            v.substitute_symbols(map),
                            c.as_ref().map(|x| x.substitute_symbols(map)),
                        )
                    })
                    .collect(),
            ),
            Expr::Transpose(m) => Expr::Transpose(Box::new(m.substitute_symbols(map))),
            other => other.clone(),
        }
    }

    /// Unwrap undefined function calls like `f(x)` into an internal collision-free synthetic symbol
    /// (`\0uf:f(x)`) that preserves full argument structure (`f(x)` != `f(-x)`) and cannot collide
    /// with ordinary user symbols like `f_x`!
    pub fn unwrap_undefined_funcs(&self) -> Expr {
        match self {
            Expr::UndefinedFunc { name, args } => {
                let parts: Vec<String> = args
                    .iter()
                    .map(|a| a.unwrap_undefined_funcs().structural_id())
                    .collect();
                Expr::Symbol(format!("\x00uf:{}({})", name, parts.join(",")))
            }
            Expr::Neg(a) => Expr::Neg(Box::new(a.unwrap_undefined_funcs())),
            Expr::Percent(a) => Expr::Percent(Box::new(a.unwrap_undefined_funcs())),
            Expr::Add(v) => Expr::Add(v.iter().map(|a| a.unwrap_undefined_funcs()).collect()),
            Expr::Mul(v) => Expr::Mul(v.iter().map(|a| a.unwrap_undefined_funcs()).collect()),
            Expr::Div(a, b) => Expr::Div(
                Box::new(a.unwrap_undefined_funcs()),
                Box::new(b.unwrap_undefined_funcs()),
            ),
            Expr::Pow(a, b) => Expr::Pow(
                Box::new(a.unwrap_undefined_funcs()),
                Box::new(b.unwrap_undefined_funcs()),
            ),
            Expr::Func { kind, args } => Expr::Func {
                kind: *kind,
                args: args.iter().map(|a| a.unwrap_undefined_funcs()).collect(),
            },
            Expr::Relation { op, lhs, rhs } => Expr::Relation {
                op: *op,
                lhs: Box::new(lhs.unwrap_undefined_funcs()),
                rhs: Box::new(rhs.unwrap_undefined_funcs()),
            },
            Expr::And(v) => Expr::And(v.iter().map(|a| a.unwrap_undefined_funcs()).collect()),
            Expr::Tuple(v) => Expr::Tuple(v.iter().map(|a| a.unwrap_undefined_funcs()).collect()),
            Expr::FiniteSet(v) => {
                Expr::FiniteSet(v.iter().map(|a| a.unwrap_undefined_funcs()).collect())
            }
            other => other.clone(),
        }
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Int(n) => write!(f, "{}", n),
            Expr::Rational(r) => {
                if r.denom() == &BigInt::from(1) {
                    write!(f, "{}", r.numer())
                } else {
                    write!(f, "({}/{})", r.numer(), r.denom())
                }
            }
            Expr::Float(_, s) => write!(f, "{}", s),
            Expr::Percent(inner) => write!(f, "{}%", inner),
            Expr::Const(c) => match c {
                MathConst::Pi => write!(f, "pi"),
                MathConst::E => write!(f, "E"),
                MathConst::I => write!(f, "I"),
                MathConst::EulerGamma => write!(f, "EulerGamma"),
                MathConst::Infinity => write!(f, "oo"),
                MathConst::NegInfinity => write!(f, "-oo"),
                MathConst::ComplexInfinity => write!(f, "zoo"),
                MathConst::NaN => write!(f, "nan"),
            },
            Expr::Symbol(s) => write!(f, "{}", s),
            Expr::UndefinedFunc { name, args } => {
                write!(f, "{}(", name)?;
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", a)?;
                }
                write!(f, ")")
            }
            Expr::Neg(a) => write!(f, "(-{})", a),
            Expr::Add(v) => {
                write!(f, "(")?;
                for (i, a) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, " + ")?;
                    }
                    write!(f, "{}", a)?;
                }
                write!(f, ")")
            }
            Expr::Mul(v) => {
                write!(f, "(")?;
                for (i, a) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, " * ")?;
                    }
                    write!(f, "{}", a)?;
                }
                write!(f, ")")
            }
            Expr::Div(a, b) => write!(f, "({} / {})", a, b),
            Expr::Pow(a, b) => write!(f, "({} ** {})", a, b),
            Expr::PlusMinus(a, b) => write!(f, "({} +- {})", a, b),
            Expr::Func { kind, args } => {
                write!(f, "{:?}(", kind)?;
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", a)?;
                }
                write!(f, ")")
            }
            Expr::Sum {
                var,
                lower,
                upper,
                body,
            } => write!(f, "Sum({}, ({}, {}, {}))", body, var, lower, upper),
            Expr::Prod {
                var,
                lower,
                upper,
                body,
            } => write!(f, "Prod({}, ({}, {}, {}))", body, var, lower, upper),
            Expr::Integral {
                var,
                lower,
                upper,
                body,
            } => write!(
                f,
                "Integral({}, ({:?}, {:?}, {:?}))",
                body, var, lower, upper
            ),
            Expr::Derivative { var, order, body } => {
                write!(f, "Derivative({}, ({}, {}))", body, var, order)
            }
            Expr::Limit {
                var,
                point,
                dir,
                body,
            } => write!(f, "Limit({}, {}, {}, {:?})", body, var, point, dir),
            Expr::Piecewise(branches) => {
                write!(f, "Piecewise([")?;
                for (i, (v, c)) in branches.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    match c {
                        Some(cond) => write!(f, "({}, {})", v, cond)?,
                        None => write!(f, "({}, otherwise)", v)?,
                    }
                }
                write!(f, "])")
            }
            Expr::Transpose(m) => write!(f, "Transpose({})", m),
            Expr::Matrix { rows, cols, data } => {
                write!(f, "Matrix({}x{}, [", rows, cols)?;
                for (i, a) in data.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", a)?;
                }
                write!(f, "])")
            }
            Expr::Tuple(v) => {
                write!(f, "(")?;
                for (i, a) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", a)?;
                }
                write!(f, ")")
            }
            Expr::FiniteSet(v) => {
                write!(f, "{{")?;
                for (i, a) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", a)?;
                }
                write!(f, "}}")
            }
            Expr::Interval {
                start,
                end,
                left_open,
                right_open,
            } => {
                write!(
                    f,
                    "{}{}, {}{}",
                    if *left_open { "(" } else { "[" },
                    start,
                    end,
                    if *right_open { ")" } else { "]" }
                )
            }
            Expr::Union(v) => {
                for (i, a) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, " U ")?;
                    }
                    write!(f, "{}", a)?;
                }
                Ok(())
            }
            Expr::Intersection(v) => {
                for (i, a) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, " & ")?;
                    }
                    write!(f, "{}", a)?;
                }
                Ok(())
            }
            Expr::SetDiff(a, b) => write!(f, "({} \\ {})", a, b),
            Expr::EmptySet => write!(f, "EmptySet"),
            Expr::Relation { op, lhs, rhs } => {
                let sym = match op {
                    RelOp::Eq => "=",
                    RelOp::Ne => "!=",
                    RelOp::Lt => "<",
                    RelOp::Le => "<=",
                    RelOp::Gt => ">",
                    RelOp::Ge => ">=",
                };
                write!(f, "({} {} {})", lhs, sym, rhs)
            }
            Expr::And(v) => {
                write!(f, "(")?;
                for (i, a) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, " & ")?;
                    }
                    write!(f, "{}", a)?;
                }
                write!(f, ")")
            }
        }
    }
}

/// Capture-avoiding binder renaming for `substitute_symbols`:
/// if any replacement target in `map` collides with `var` (for a free var occurring in `body`),
/// alpha-rename the bound variable `var` to a fresh name that does not collide with `map` or `body`.
fn capture_avoiding_binder(
    var: &str,
    map: &std::collections::HashMap<String, String>,
    body: &Expr,
) -> (String, std::collections::HashMap<String, String>) {
    let mut inner = map.clone();
    inner.remove(var);
    let body_free = body.free_symbols();
    let would_capture = inner
        .iter()
        .any(|(src, dst)| dst == var && body_free.contains(src));
    if !would_capture {
        return (var.to_string(), inner);
    }
    let mut counter = 0usize;
    let fresh = loop {
        let cand = format!("__bv_{}_{}", var, counter);
        if !body_free.contains(&cand)
            && !map.values().any(|v| v == &cand)
            && !map.contains_key(&cand)
        {
            break cand;
        }
        counter += 1;
    };
    inner.insert(var.to_string(), fresh.clone());
    (fresh, inner)
}
