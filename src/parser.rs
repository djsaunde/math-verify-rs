//! Hand-written, budget-bounded recursive-descent parser for LaTeX and plain math expressions.
//!
//! Directly replaces `latex2sympy2_extended`'s pure-Python ANTLR4 runtime (which accounted for
//! ~75% of wall-clock runtime in upstream `huggingface/Math-Verify`).

use crate::ast::{Expr, FuncKind, MathConst, RelOp};
use crate::config::BudgetConfig;
use crate::lexer::{tokenize, ParseError, Token};
use num_bigint::BigInt;

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    depth: usize,
    nodes: usize,
    budget: BudgetConfig,
    treat_as_complex: bool,
}

impl<'a> Parser<'a> {
    fn new(tokens: &'a [Token], budget: BudgetConfig, treat_as_complex: bool) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
            nodes: 0,
            budget,
            treat_as_complex,
        }
    }

    #[inline]
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.pos + offset)
    }

    #[inline]
    fn next(&mut self) -> Option<&Token> {
        let t = self.tokens.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    #[inline]
    fn bump_node(&mut self) -> Result<(), ParseError> {
        self.nodes += 1;
        if self.nodes > self.budget.max_ast_nodes {
            return Err(ParseError::BudgetExceeded("max_ast_nodes"));
        }
        Ok(())
    }

    #[inline]
    fn enter(&mut self) -> Result<(), ParseError> {
        self.depth += 1;
        if self.depth > self.budget.max_depth {
            return Err(ParseError::BudgetExceeded("max_depth"));
        }
        Ok(())
    }

    #[inline]
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    /// Top-level entry: handles comma/semicolon-separated sequences (`1, 2, 3`, `p=5,q=2;p=7,q=2`, `a=4,-8,-10`).
    fn parse_top_level(&mut self) -> Result<Expr, ParseError> {
        // Check if semicolons separate groups of comma-separated items
        if self.has_top_level_token(&Token::Semicolon) {
            let mut semi_groups = Vec::new();
            loop {
                if self.peek().is_none() {
                    break;
                }
                let group = self.parse_comma_list()?;
                semi_groups.push(group);
                if matches!(self.peek(), Some(Token::Semicolon)) {
                    self.next();
                } else {
                    break;
                }
            }
            if semi_groups.is_empty() {
                return Err(ParseError::UnexpectedEof);
            }
            if semi_groups.len() == 1 {
                return Ok(semi_groups.into_iter().next().unwrap());
            }
            // If each semicolon group was a FiniteSet of assignments like `p=5,q=2;p=7,q=2`,
            // convert each group's assignment RHS values into a Tuple so `(5,2),(7,2)` matches!
            let all_assign_groups = semi_groups.iter().all(|g| match g {
                Expr::FiniteSet(items) => {
                    items.len() >= 2 && items.iter().all(|e| e.is_assignment_relation())
                }
                _ => false,
            });
            if all_assign_groups {
                let tuples: Vec<Expr> = semi_groups
                    .into_iter()
                    .map(|g| match g {
                        Expr::FiniteSet(items) => {
                            let rhs_vals: Vec<Expr> = items
                                .into_iter()
                                .map(|e| unwrap_assignment_rhs(e))
                                .collect();
                            Expr::Tuple(rhs_vals)
                        }
                        other => other,
                    })
                    .collect();
                return Ok(Expr::FiniteSet(tuples));
            }
            return Ok(Expr::FiniteSet(semi_groups));
        }

        self.parse_comma_list()
    }

    fn has_top_level_token(&self, target: &Token) -> bool {
        let mut paren = 0i32;
        let mut bracket = 0i32;
        let mut brace = 0i32;
        for t in &self.tokens[self.pos..] {
            match t {
                Token::LParen => paren += 1,
                Token::RParen => paren -= 1,
                Token::LBracket => bracket += 1,
                Token::RBracket => bracket -= 1,
                Token::LBrace | Token::LSetBrace => brace += 1,
                Token::RBrace | Token::RSetBrace => brace -= 1,
                x if x == target && paren == 0 && bracket == 0 && brace == 0 => return true,
                _ => {}
            }
        }
        false
    }

    fn parse_comma_list(&mut self) -> Result<Expr, ParseError> {
        let first = self.parse_relation()?;
        if !matches!(self.peek(), Some(Token::Comma)) {
            return Ok(first);
        }
        let mut items = vec![first];
        while matches!(self.peek(), Some(Token::Comma)) {
            self.next();
            if self.peek().is_none() || matches!(self.peek(), Some(Token::Semicolon)) {
                break;
            }
            items.push(self.parse_relation()?);
        }
        // Handle `a = 4, -8, -10` -> unwrap leading assignment to `FiniteSet([4, -8, -10])`
        // and `x = -5, p = 14/3` -> keep both as FiniteSet (verifier unwraps assignments when needed)
        if items.len() == 1 {
            return Ok(items.into_iter().next().unwrap());
        }
        // Flatten PlusMinus inside comma lists (e.g. `{1±sqrt(5), -2}` or `x = 1/2, x = (-1±sqrt(13))/4`)
        Ok(Expr::FiniteSet(expand_top_level_plus_minus(items)))
    }

    /// Parse relations & chained relations (`1 <= |z| <= 3/2`, `x = 5+5+1 = 7 = 11`, `x = 1/3 \approx 1.3`, `z \in [0, 1]`).
    fn parse_relation(&mut self) -> Result<Expr, ParseError> {
        self.enter()?;
        let first = self.parse_set_op()?;

        let mut ops: Vec<(RelOp, bool)> = Vec::new(); // (op, is_approx)
        let mut terms: Vec<Expr> = vec![first];

        loop {
            let op_info = match self.peek() {
                Some(Token::Eq) => Some((RelOp::Eq, false)),
                Some(Token::Ne) => Some((RelOp::Ne, false)),
                Some(Token::Lt) => Some((RelOp::Lt, false)),
                Some(Token::Le) => Some((RelOp::Le, false)),
                Some(Token::Gt) => Some((RelOp::Gt, false)),
                Some(Token::Ge) => Some((RelOp::Ge, false)),
                Some(Token::Approx) => Some((RelOp::Eq, true)),
                Some(Token::In) => Some((RelOp::Eq, false)),
                _ => None,
            };
            let Some((op, is_approx)) = op_info else {
                break;
            };
            self.next();
            let rhs = self.parse_set_op()?;
            ops.push((op, is_approx));
            terms.push(rhs);
        }

        self.leave();

        if ops.is_empty() {
            return Ok(terms.into_iter().next().unwrap());
        }

        // If the chain has at least one exact `=` followed by `\approx`, drop the trailing approximation(s),
        // matching `test_all.py`: `$x = 1/3 \approx 1.3$` -> `x = 1/3` and `$x = 5+5+1 = 1/3 \approx 11$` -> `x = 1/3`.
        let has_non_approx = ops.iter().any(|&(_, is_approx)| !is_approx);
        if has_non_approx {
            while let Some(&(_, true)) = ops.last() {
                ops.pop();
                terms.pop();
            }
        }

        if ops.len() == 1 {
            self.bump_node()?;
            return Ok(Expr::Relation {
                op: ops[0].0,
                lhs: Box::new(terms.remove(0)),
                rhs: Box::new(terms.remove(0)),
            });
        }

        let mut rels = Vec::with_capacity(ops.len());
        for idx in 0..ops.len() {
            self.bump_node()?;
            rels.push(Expr::Relation {
                op: ops[idx].0,
                lhs: Box::new(terms[idx].clone()),
                rhs: Box::new(terms[idx + 1].clone()),
            });
        }
        Ok(Expr::And(rels))
    }

    /// Parse set operations (`\cup`, `\cap`, `\setminus`).
    fn parse_set_op(&mut self) -> Result<Expr, ParseError> {
        self.enter()?;
        let mut left = self.parse_ratio()?;
        loop {
            match self.peek() {
                Some(Token::Cup) => {
                    self.next();
                    let right = self.parse_ratio()?;
                    self.bump_node()?;
                    left = match left {
                        Expr::Union(mut v) => {
                            v.push(right);
                            Expr::Union(v)
                        }
                        other => Expr::Union(vec![other, right]),
                    };
                }
                Some(Token::Cap) => {
                    self.next();
                    let right = self.parse_ratio()?;
                    self.bump_node()?;
                    left = match left {
                        Expr::Intersection(mut v) => {
                            v.push(right);
                            Expr::Intersection(v)
                        }
                        other => Expr::Intersection(vec![other, right]),
                    };
                }
                Some(Token::SetMinus) => {
                    self.next();
                    let right = self.parse_ratio()?;
                    self.bump_node()?;
                    left = Expr::SetDiff(Box::new(left), Box::new(right));
                }
                _ => break,
            }
        }
        self.leave();
        Ok(left)
    }

    /// Parse ratios `a : b` as `Div(a, b)` (handles `7:32`, `S_{MBCN}:S`, `12:00`).
    fn parse_ratio(&mut self) -> Result<Expr, ParseError> {
        self.enter()?;
        let mut left = self.parse_add()?;
        while matches!(self.peek(), Some(Token::Colon)) {
            self.next();
            let right = self.parse_add()?;
            self.bump_node()?;
            left = Expr::Div(Box::new(left), Box::new(right));
        }
        self.leave();
        Ok(left)
    }

    /// Parse `+`, `-`, `\pm`, `\mp`.
    fn parse_add(&mut self) -> Result<Expr, ParseError> {
        self.enter()?;
        let mut left = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(Token::Plus) => {
                    self.next();
                    let right = self.parse_mul()?;
                    self.bump_node()?;
                    left = push_add(left, right);
                }
                Some(Token::Minus) => {
                    self.next();
                    let right = self.parse_mul()?;
                    self.bump_node()?;
                    left = push_add(left, Expr::Neg(Box::new(right)));
                }
                Some(Token::PlusMinus) | Some(Token::MinusPlus) => {
                    self.next();
                    let right = self.parse_mul()?;
                    self.bump_node()?;
                    left = Expr::PlusMinus(Box::new(left), Box::new(right));
                }
                _ => break,
            }
        }
        self.leave();
        Ok(left)
    }

    /// Parse explicit & implicit multiplication, division, and modulo.
    fn parse_mul(&mut self) -> Result<Expr, ParseError> {
        self.enter()?;
        let mut left = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(Token::Star) => {
                    self.next();
                    let right = self.parse_unary()?;
                    self.bump_node()?;
                    left = push_mul(left, right);
                }
                Some(Token::Slash) => {
                    self.next();
                    let right = self.parse_unary()?;
                    self.bump_node()?;
                    left = Expr::Div(Box::new(left), Box::new(right));
                }
                Some(Token::Cmd(c)) if c == "mod" || c == "bmod" || c == "pmod" => {
                    self.next();
                    let right = self.parse_unary()?;
                    self.bump_node()?;
                    left = Expr::Func {
                        kind: FuncKind::Mod,
                        args: vec![left, right],
                    };
                }
                Some(tok) if can_start_implicit_mul(tok) => {
                    // Check mixed-number juxtaposition: `15\frac{39}{40}` -> `15 + 39/40`,
                    // `-15\frac{39}{40}` -> `-(15 + 39/40)` (matching latex2sympy2_extended).
                    let next_is_frac = matches!(tok, Token::Cmd(c) if c == "frac");
                    let right = self.parse_pow()?;
                    self.bump_node()?;
                    if next_is_frac && is_positive_int_fraction(&right) {
                        match &left {
                            Expr::Int(n) if n > &BigInt::from(0) => {
                                left = push_add(left, right);
                                continue;
                            }
                            Expr::Neg(inner) => {
                                if let Expr::Int(n) = &**inner {
                                    if n > &BigInt::from(0) {
                                        left = Expr::Neg(Box::new(push_add(
                                            Expr::Int(n.clone()),
                                            right,
                                        )));
                                        continue;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    left = push_mul(left, right);
                }
                _ => break,
            }
        }
        self.leave();
        Ok(left)
    }

    /// Parse unary `+`, `-`, `\pm`.
    fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        self.enter()?;
        let res = match self.peek() {
            Some(Token::Plus) => {
                self.next();
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.next();
                let inner = self.parse_unary()?;
                self.bump_node()?;
                // Handle `-\infty` cleanly
                if matches!(inner, Expr::Const(MathConst::Infinity)) {
                    Ok(Expr::Const(MathConst::NegInfinity))
                } else {
                    Ok(Expr::Neg(Box::new(inner)))
                }
            }
            Some(Token::PlusMinus) | Some(Token::MinusPlus) => {
                self.next();
                let inner = self.parse_unary()?;
                self.bump_node()?;
                Ok(Expr::PlusMinus(Box::new(Expr::zero()), Box::new(inner)))
            }
            _ => self.parse_pow(),
        };
        self.leave();
        res
    }

    /// Parse right-associative exponentiation `base ^ exp` / `base ** exp`.
    fn parse_pow(&mut self) -> Result<Expr, ParseError> {
        self.enter()?;
        let mut base = self.parse_postfix()?;

        if matches!(self.peek(), Some(Token::Caret | Token::DoubleStar)) {
            let is_caret = matches!(self.peek(), Some(Token::Caret));
            self.next();

            // Check for degree notation `90^\circ` or `90^{\circ}`
            if is_caret {
                if matches!(self.peek(), Some(Token::Degree)) {
                    self.next();
                    self.leave();
                    return Ok(base);
                }
                if matches!(self.peek(), Some(Token::LBrace))
                    && matches!(self.peek_at(1), Some(Token::Degree))
                    && matches!(self.peek_at(2), Some(Token::RBrace))
                {
                    self.pos += 3;
                    self.leave();
                    return Ok(base);
                }
            }

            let exp = if is_caret {
                self.parse_script_arg()?
            } else {
                self.parse_unary()?
            };
            self.bump_node()?;
            base = Expr::Pow(Box::new(base), Box::new(exp));
        }

        // Trailing postfix after power like `x^2!` or `(1/2)%`
        while matches!(self.peek(), Some(Token::Bang | Token::Percent | Token::Degree)) {
            match self.next() {
                Some(Token::Bang) => {
                    self.bump_node()?;
                    base = Expr::Func {
                        kind: FuncKind::Factorial,
                        args: vec![base],
                    };
                }
                Some(Token::Percent) => {
                    self.bump_node()?;
                    base = Expr::Percent(Box::new(base));
                }
                Some(Token::Degree) => {}
                _ => {}
            }
        }

        self.leave();
        Ok(base)
    }

    /// Parse postfix `!`, `%`, `°`.
    fn parse_postfix(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Some(Token::Bang) => {
                    self.next();
                    self.bump_node()?;
                    expr = Expr::Func {
                        kind: FuncKind::Factorial,
                        args: vec![expr],
                    };
                }
                Some(Token::Percent) => {
                    self.next();
                    self.bump_node()?;
                    expr = Expr::Percent(Box::new(expr));
                }
                Some(Token::Degree) => {
                    self.next();
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    /// Parse a single subscript/superscript argument (either `{expr}` or a single atomic token/unary).
    fn parse_script_arg(&mut self) -> Result<Expr, ParseError> {
        if matches!(self.peek(), Some(Token::LBrace)) {
            self.next();
            let expr = self.parse_add()?;
            if matches!(self.peek(), Some(Token::RBrace)) {
                self.next();
            }
            Ok(expr)
        } else {
            self.parse_unary()
        }
    }

    /// Parse a raw braced group `{...}` as a full expression.
    fn parse_braced_expr(&mut self) -> Result<Expr, ParseError> {
        if matches!(self.peek(), Some(Token::LBrace)) {
            self.next();
            let expr = self.parse_add()?;
            if matches!(self.peek(), Some(Token::RBrace)) {
                self.next();
            }
            Ok(expr)
        } else {
            self.parse_primary()
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        self.enter()?;
        let res = self.parse_primary_inner();
        self.leave();
        res
    }

    fn parse_primary_inner(&mut self) -> Result<Expr, ParseError> {
        let tok = self.peek().cloned().ok_or(ParseError::UnexpectedEof)?;

        match tok {
            Token::Number(s) => {
                self.next();
                // Check for base notation like `204_5` or `1112112_3`
                if matches!(self.peek(), Some(Token::Underscore)) {
                    self.next();
                    let base_expr = self.parse_script_arg()?;
                    let base_str = base_expr.to_string();
                    self.bump_node()?;
                    return Ok(Expr::Symbol(format!("{}_{}", s, base_str)));
                }
                self.bump_node()?;
                parse_number_literal(&s)
            }

            Token::Text(t) => {
                self.next();
                self.bump_node()?;
                // Handle single-letter `e` as Symbol("e") so `sympy_compare_symbols` matches `E` or `e`
                Ok(Expr::Symbol(t))
            }

            Token::EmptySet => {
                self.next();
                self.bump_node()?;
                Ok(Expr::EmptySet)
            }

            Token::Ident(name) => {
                self.next();
                // Constants `e` and `i`
                if name == "e" && !matches!(self.peek(), Some(Token::Underscore | Token::LParen)) {
                    self.bump_node()?;
                    return Ok(Expr::Const(MathConst::E));
                }
                if name == "i"
                    && self.treat_as_complex
                    && !matches!(self.peek(), Some(Token::Underscore | Token::LParen))
                {
                    self.bump_node()?;
                    return Ok(Expr::Const(MathConst::I));
                }

                // Optional subscript: `a_3`, `a_{37}`, `S_{MBCN}`, `F_{n-k-1}`
                if matches!(self.peek(), Some(Token::Underscore)) {
                    self.next();
                    let sub_expr = self.parse_script_arg()?;
                    self.bump_node()?;
                    match &sub_expr {
                        Expr::Int(_) | Expr::Symbol(_) => {
                            let full_name = format!("{}_{}", name, sub_expr);
                            // Check if followed by `(args)` like `f_1(x)`
                            if matches!(self.peek(), Some(Token::LParen))
                                && is_likely_function_name(&name)
                            {
                                let args = self.parse_paren_arg_list()?;
                                return Ok(Expr::UndefinedFunc {
                                    name: full_name,
                                    args,
                                });
                            }
                            return Ok(Expr::Symbol(full_name));
                        }
                        Expr::Mul(factors)
                            if factors.iter().all(|f| matches!(f, Expr::Symbol(_))) =>
                        {
                            // e.g. `S_{MBCN}` -> `S_MBCN`
                            let joined: String = factors
                                .iter()
                                .filter_map(|f| match f {
                                    Expr::Symbol(s) => Some(s.as_str()),
                                    _ => None,
                                })
                                .collect();
                            return Ok(Expr::Symbol(format!("{}_{}", name, joined)));
                        }
                        _ => {
                            // Dynamic expression subscript like `F_{n-k-1}`!
                            return Ok(Expr::UndefinedFunc {
                                name: format!("__sub_{}", name),
                                args: vec![sub_expr],
                            });
                        }
                    }
                }

                // Undefined function call like `f(x)`, `p(8)`, `W(n)`, `q(-1)`
                // Be careful: `(x+1)` after `x` in `x(x+1)` is multiplication, whereas `f(x)`, `g(x)`, `h(x)`, `p(x)`, `q(x)`, `W(n)`, `F(x)`, `P(x)` are function calls!
                if matches!(self.peek(), Some(Token::LParen)) && is_likely_function_name(&name) {
                    let args = self.parse_paren_arg_list()?;
                    self.bump_node()?;
                    return Ok(Expr::UndefinedFunc { name, args });
                }

                self.bump_node()?;
                Ok(Expr::Symbol(name))
            }

            Token::Cmd(cmd) => {
                self.next();
                self.parse_command(&cmd)
            }

            Token::LParen => self.parse_paren_or_interval(),
            Token::LBracket => self.parse_bracket_interval(),
            Token::LSetBrace => self.parse_set_braces(),
            Token::LBrace => self.parse_curly_braces(),
            Token::LAngle => self.parse_angle_tuple(),
            Token::Pipe => self.parse_abs_pipes(),
            Token::LFloor => {
                self.next();
                let inner = self.parse_add()?;
                if matches!(self.peek(), Some(Token::RFloor)) {
                    self.next();
                }
                self.bump_node()?;
                Ok(Expr::Func {
                    kind: FuncKind::Floor,
                    args: vec![inner],
                })
            }
            Token::LCeil => {
                self.next();
                let inner = self.parse_add()?;
                if matches!(self.peek(), Some(Token::RCeil)) {
                    self.next();
                }
                self.bump_node()?;
                Ok(Expr::Func {
                    kind: FuncKind::Ceil,
                    args: vec![inner],
                })
            }
            Token::BeginEnv(env) => {
                self.next();
                self.parse_environment(&env)
            }

            other => Err(ParseError::UnexpectedToken(format!("{:?}", other))),
        }
    }

    fn parse_command(&mut self, cmd: &str) -> Result<Expr, ParseError> {
        match cmd {
            "pi" => {
                self.bump_node()?;
                Ok(Expr::Const(MathConst::Pi))
            }
            "infty" => {
                self.bump_node()?;
                Ok(Expr::Const(MathConst::Infinity))
            }
            "i" => {
                self.bump_node()?;
                Ok(if self.treat_as_complex {
                    Expr::Const(MathConst::I)
                } else {
                    Expr::Symbol("i".into())
                })
            }
            "Gamma" => {
                // `test_gamma_func.py`: `\Gamma(\frac{\pi}{12})` is Gamma function,
                // while `\Gamma * (\frac{\pi}{12})` is EulerGamma constant!
                if matches!(self.peek(), Some(Token::LParen | Token::LBrace)) {
                    let arg = self.parse_func_arg()?;
                    self.bump_node()?;
                    Ok(Expr::Func {
                        kind: FuncKind::Gamma,
                        args: vec![arg],
                    })
                } else {
                    self.bump_node()?;
                    Ok(Expr::Const(MathConst::EulerGamma))
                }
            }
            "frac" => {
                let num = self.parse_braced_expr()?;
                let den = self.parse_braced_expr()?;
                self.bump_node()?;
                Ok(Expr::Div(Box::new(num), Box::new(den)))
            }
            "sqrt" => {
                if matches!(self.peek(), Some(Token::LBracket)) {
                    self.next();
                    let root = self.parse_add()?;
                    if matches!(self.peek(), Some(Token::RBracket)) {
                        self.next();
                    }
                    let arg = self.parse_braced_expr()?;
                    self.bump_node()?;
                    Ok(Expr::Pow(
                        Box::new(arg),
                        Box::new(Expr::Div(Box::new(Expr::one()), Box::new(root))),
                    ))
                } else {
                    let arg = self.parse_braced_expr()?;
                    self.bump_node()?;
                    Ok(Expr::Func {
                        kind: FuncKind::Sqrt,
                        args: vec![arg],
                    })
                }
            }
            "cbrt" => {
                let arg = self.parse_braced_expr()?;
                self.bump_node()?;
                Ok(Expr::Func {
                    kind: FuncKind::Cbrt,
                    args: vec![arg],
                })
            }
            "binom" => {
                let n = self.parse_braced_expr()?;
                let k = self.parse_braced_expr()?;
                self.bump_node()?;
                Ok(Expr::Func {
                    kind: FuncKind::Binom,
                    args: vec![n, k],
                })
            }
            "sum" | "prod" => {
                let is_sum = cmd == "sum";
                let mut lower_var = "k".to_string();
                let mut lower_expr = Expr::zero();
                let mut upper_expr = Expr::Const(MathConst::Infinity);

                for _ in 0..2 {
                    match self.peek() {
                        Some(Token::Underscore) => {
                            self.next();
                            let sub = if matches!(self.peek(), Some(Token::LBrace)) {
                                self.next();
                                let r = self.parse_relation()?;
                                if matches!(self.peek(), Some(Token::RBrace)) {
                                    self.next();
                                }
                                r
                            } else {
                                self.parse_script_arg()?
                            };
                            if let Expr::Relation {
                                op: RelOp::Eq,
                                lhs,
                                rhs,
                            } = sub
                            {
                                if let Expr::Symbol(v) = *lhs {
                                    lower_var = v;
                                }
                                lower_expr = *rhs;
                            } else {
                                lower_expr = sub;
                            }
                        }
                        Some(Token::Caret) => {
                            self.next();
                            upper_expr = self.parse_script_arg()?;
                        }
                        _ => break,
                    }
                }
                let body = self.parse_mul()?;
                self.bump_node()?;
                if is_sum {
                    Ok(Expr::Sum {
                        var: lower_var,
                        lower: Box::new(lower_expr),
                        upper: Box::new(upper_expr),
                        body: Box::new(body),
                    })
                } else {
                    Ok(Expr::Prod {
                        var: lower_var,
                        lower: Box::new(lower_expr),
                        upper: Box::new(upper_expr),
                        body: Box::new(body),
                    })
                }
            }
            "int" => {
                let mut lower = None;
                let mut upper = None;
                for _ in 0..2 {
                    match self.peek() {
                        Some(Token::Underscore) => {
                            self.next();
                            lower = Some(Box::new(self.parse_script_arg()?));
                        }
                        Some(Token::Caret) => {
                            self.next();
                            upper = Some(Box::new(self.parse_script_arg()?));
                        }
                        _ => break,
                    }
                }
                let body = self.parse_mul()?;
                self.bump_node()?;
                Ok(Expr::Integral {
                    var: None,
                    lower,
                    upper,
                    body: Box::new(body),
                })
            }
            "lim" => {
                let mut var = "x".to_string();
                let mut point = Expr::zero();
                if matches!(self.peek(), Some(Token::Underscore)) {
                    self.next();
                    if matches!(self.peek(), Some(Token::LBrace)) {
                        self.next();
                        if let Some(Token::Ident(v)) = self.peek().cloned() {
                            self.next();
                            var = v;
                        }
                        if matches!(self.peek(), Some(Token::To)) {
                            self.next();
                            point = self.parse_add()?;
                        }
                        if matches!(self.peek(), Some(Token::RBrace)) {
                            self.next();
                        }
                    }
                }
                let body = self.parse_mul()?;
                self.bump_node()?;
                Ok(Expr::Limit {
                    var,
                    point: Box::new(point),
                    body: Box::new(body),
                })
            }
            "log" | "lg" => {
                let mut base_opt = if cmd == "lg" {
                    Some(Expr::int(10))
                } else {
                    None
                };
                let mut power_opt = None;
                for _ in 0..2 {
                    match self.peek() {
                        Some(Token::Underscore) => {
                            self.next();
                            base_opt = Some(self.parse_script_arg()?);
                        }
                        Some(Token::Caret) => {
                            self.next();
                            power_opt = Some(self.parse_script_arg()?);
                        }
                        _ => break,
                    }
                }
                let arg = self.parse_func_arg()?;
                self.bump_node()?;
                let mut res = if let Some(base) = base_opt {
                    Expr::Func {
                        kind: FuncKind::Log,
                        args: vec![arg, base],
                    }
                } else {
                    Expr::Func {
                        kind: FuncKind::Log10,
                        args: vec![arg],
                    }
                };
                if let Some(p) = power_opt {
                    res = Expr::Pow(Box::new(res), Box::new(p));
                }
                Ok(res)
            }
            _ => {
                // Standard unary / multi-arg built-in functions
                if let Some(kind) = cmd_to_func_kind(cmd) {
                    // Support `\sin^2(y)` and `\sin^{-1}(x)`
                    let mut power_opt = None;
                    if matches!(self.peek(), Some(Token::Caret)) {
                        self.next();
                        power_opt = Some(self.parse_script_arg()?);
                    }
                    let (final_kind, remaining_pow) = match (&power_opt, invert_trig_func(kind)) {
                        (Some(Expr::Neg(inner)), Some(inv)) if matches!(**inner, Expr::Int(ref n) if *n == BigInt::from(1)) => {
                            (inv, None)
                        }
                        (Some(Expr::Int(n)), Some(inv)) if *n == BigInt::from(-1) => (inv, None),
                        _ => (kind, power_opt),
                    };

                    let args = if matches!(
                        final_kind,
                        FuncKind::Gcd | FuncKind::Lcm | FuncKind::Max | FuncKind::Min
                    ) && matches!(self.peek(), Some(Token::LParen))
                    {
                        self.parse_paren_arg_list()?
                    } else {
                        vec![self.parse_func_arg()?]
                    };

                    self.bump_node()?;
                    let mut call = Expr::Func {
                        kind: final_kind,
                        args,
                    };
                    if let Some(p) = remaining_pow {
                        call = Expr::Pow(Box::new(call), Box::new(p));
                    }
                    return Ok(call);
                }

                // Standard Greek / mathematical symbol commands; reject unknown bogus commands like `\zzz`
                // so `parse_latex_with_last_eq_fallback` can fall back cleanly.
                if !is_known_latex_symbol_cmd(cmd) {
                    return Err(ParseError::InvalidSyntax(format!("unknown latex command: \\{}", cmd)));
                }
                let mut sym = cmd.to_string();
                if matches!(self.peek(), Some(Token::Underscore)) {
                    self.next();
                    let sub = self.parse_script_arg()?;
                    sym = format!("{}_{}", sym, sub);
                }
                self.bump_node()?;
                Ok(Expr::Symbol(sym))
            }
        }
    }

    fn parse_func_arg(&mut self) -> Result<Expr, ParseError> {
        match self.peek() {
            Some(Token::LParen) => {
                self.next();
                let e = self.parse_add()?;
                if matches!(self.peek(), Some(Token::RParen)) {
                    self.next();
                }
                Ok(e)
            }
            Some(Token::LBrace) => {
                self.next();
                let e = self.parse_add()?;
                if matches!(self.peek(), Some(Token::RBrace)) {
                    self.next();
                }
                Ok(e)
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_paren_arg_list(&mut self) -> Result<Vec<Expr>, ParseError> {
        // Expect `(`
        self.next();
        let mut args = Vec::new();
        if matches!(self.peek(), Some(Token::RParen)) {
            self.next();
            return Ok(args);
        }
        loop {
            args.push(self.parse_add()?);
            if matches!(self.peek(), Some(Token::Comma)) {
                self.next();
            } else {
                break;
            }
        }
        if matches!(self.peek(), Some(Token::RParen)) {
            self.next();
        }
        Ok(args)
    }

    fn parse_paren_or_interval(&mut self) -> Result<Expr, ParseError> {
        self.next(); // consume `(`
        if matches!(self.peek(), Some(Token::RParen)) {
            self.next();
            return Ok(Expr::Tuple(vec![]));
        }

        let first = self.parse_set_op()?;

        // Check for comma or semicolon separated tuple/interval
        if matches!(self.peek(), Some(Token::Comma | Token::Semicolon)) {
            let sep = self.peek().cloned().unwrap();
            let mut elems = vec![first];
            while self.peek() == Some(&sep) {
                self.next();
                if matches!(self.peek(), Some(Token::RParen | Token::RBracket)) {
                    break;
                }
                elems.push(self.parse_set_op()?);
            }
            let right_open = match self.peek() {
                Some(Token::RParen) => {
                    self.next();
                    true
                }
                Some(Token::RBracket) => {
                    self.next();
                    false
                }
                _ => true,
            };
            self.bump_node()?;
            if elems.len() == 2 {
                // `(a, b]` is ALWAYS a half-open interval!
                if !right_open {
                    return Ok(Expr::Interval {
                        start: Box::new(elems.remove(0)),
                        end: Box::new(elems.remove(0)),
                        left_open: true,
                        right_open: false,
                    });
                }
                // `(a, b)` with `a < b` (numeric/inf) -> open Interval (matching latex2sympy2),
                // otherwise ordered Tuple!
                if is_valid_interval_endpoints(&elems[0], &elems[1]) {
                    return Ok(Expr::Interval {
                        start: Box::new(elems.remove(0)),
                        end: Box::new(elems.remove(0)),
                        left_open: true,
                        right_open: true,
                    });
                }
            }
            return Ok(Expr::Tuple(elems));
        }

        if matches!(self.peek(), Some(Token::RParen)) {
            self.next();
        }
        Ok(first)
    }

    fn parse_bracket_interval(&mut self) -> Result<Expr, ParseError> {
        self.next(); // consume `[`
        let first = self.parse_set_op()?;
        if matches!(self.peek(), Some(Token::Comma | Token::Semicolon)) {
            let sep = self.peek().cloned().unwrap();
            let mut elems = vec![first];
            while self.peek() == Some(&sep) {
                self.next();
                if matches!(self.peek(), Some(Token::RBracket | Token::RParen)) {
                    break;
                }
                elems.push(self.parse_set_op()?);
            }
            let right_open = match self.peek() {
                Some(Token::RParen) => {
                    self.next();
                    true
                }
                Some(Token::RBracket) => {
                    self.next();
                    false
                }
                _ => false,
            };
            self.bump_node()?;
            if elems.len() == 2 {
                return Ok(Expr::Interval {
                    start: Box::new(elems.remove(0)),
                    end: Box::new(elems.remove(0)),
                    left_open: false,
                    right_open,
                });
            }
            return Ok(Expr::Tuple(elems));
        }
        if matches!(self.peek(), Some(Token::RBracket)) {
            self.next();
        }
        Ok(first)
    }

    fn parse_set_braces(&mut self) -> Result<Expr, ParseError> {
        self.next(); // consume `\{`
        if matches!(self.peek(), Some(Token::RSetBrace | Token::RBrace)) {
            self.next();
            return Ok(Expr::EmptySet);
        }
        let mut elems = Vec::new();
        loop {
            elems.push(self.parse_relation()?);
            if matches!(self.peek(), Some(Token::Comma | Token::Semicolon)) {
                self.next();
                if matches!(self.peek(), Some(Token::RSetBrace | Token::RBrace)) {
                    break;
                }
            } else {
                break;
            }
        }
        if matches!(self.peek(), Some(Token::RSetBrace | Token::RBrace)) {
            self.next();
        }
        self.bump_node()?;
        Ok(Expr::FiniteSet(expand_top_level_plus_minus(elems)))
    }

    fn parse_curly_braces(&mut self) -> Result<Expr, ParseError> {
        self.next(); // consume `{`
        if matches!(self.peek(), Some(Token::RBrace)) {
            self.next();
            return Ok(Expr::EmptySet);
        }
        let first = self.parse_relation()?;
        if matches!(self.peek(), Some(Token::Comma | Token::Semicolon)) {
            let mut elems = vec![first];
            while matches!(self.peek(), Some(Token::Comma | Token::Semicolon)) {
                self.next();
                if matches!(self.peek(), Some(Token::RBrace)) {
                    break;
                }
                elems.push(self.parse_relation()?);
            }
            if matches!(self.peek(), Some(Token::RBrace)) {
                self.next();
            }
            self.bump_node()?;
            return Ok(Expr::FiniteSet(expand_top_level_plus_minus(elems)));
        }
        if matches!(self.peek(), Some(Token::RBrace)) {
            self.next();
        }
        Ok(first)
    }

    fn parse_angle_tuple(&mut self) -> Result<Expr, ParseError> {
        self.next(); // consume `\langle`
        let mut elems = Vec::new();
        if !matches!(self.peek(), Some(Token::RAngle)) {
            loop {
                elems.push(self.parse_add()?);
                if matches!(self.peek(), Some(Token::Comma)) {
                    self.next();
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(Token::RAngle)) {
            self.next();
        }
        self.bump_node()?;
        Ok(Expr::Tuple(elems))
    }

    fn parse_abs_pipes(&mut self) -> Result<Expr, ParseError> {
        self.next(); // consume `|`
        let inner = self.parse_add()?;
        if matches!(self.peek(), Some(Token::Pipe)) {
            self.next();
        }
        self.bump_node()?;
        Ok(Expr::Func {
            kind: FuncKind::Abs,
            args: vec![inner],
        })
    }

    fn parse_environment(&mut self, env: &str) -> Result<Expr, ParseError> {
        let is_matrix = matches!(
            env,
            "pmatrix" | "bmatrix" | "Bmatrix" | "vmatrix" | "Vmatrix" | "matrix" | "array" | "smallmatrix"
        );
        if !is_matrix {
            // For `cases`, `align*`, etc., parse contents up to `\end{...}`
            let mut items = Vec::new();
            while let Some(tok) = self.peek() {
                if matches!(tok, Token::EndEnv(_)) {
                    self.next();
                    break;
                }
                if matches!(tok, Token::RowSep | Token::ColSep) {
                    self.next();
                    continue;
                }
                items.push(self.parse_relation()?);
            }
            if items.is_empty() {
                return Err(ParseError::InvalidSyntax(format!("empty env {}", env)));
            }
            return Ok(items.pop().unwrap());
        }

        let mut rows_vec: Vec<Vec<Expr>> = Vec::new();
        let mut current_row: Vec<Expr> = Vec::new();

        while let Some(tok) = self.peek() {
            match tok {
                Token::EndEnv(_) => {
                    self.next();
                    break;
                }
                Token::RowSep => {
                    self.next();
                    if !current_row.is_empty() {
                        rows_vec.push(std::mem::take(&mut current_row));
                    }
                }
                Token::ColSep => {
                    self.next();
                }
                _ => {
                    current_row.push(self.parse_add()?);
                }
            }
        }
        if !current_row.is_empty() {
            rows_vec.push(current_row);
        }
        if rows_vec.is_empty() {
            return Err(ParseError::InvalidSyntax("empty matrix".into()));
        }
        let rows = rows_vec.len();
        let cols = rows_vec[0].len();
        if cols == 0 || rows_vec.iter().any(|r| r.len() != cols) {
            return Err(ParseError::InvalidSyntax("ragged matrix".into()));
        }
        let data: Vec<Expr> = rows_vec.into_iter().flatten().collect();
        self.bump_node()?;
        let mat = Expr::Matrix { rows, cols, data };
        if env == "vmatrix" {
            Ok(Expr::Func {
                kind: FuncKind::Det,
                args: vec![mat],
            })
        } else {
            Ok(mat)
        }
    }
}

fn push_add(left: Expr, right: Expr) -> Expr {
    match left {
        Expr::Add(mut v) => {
            v.push(right);
            Expr::Add(v)
        }
        other => Expr::Add(vec![other, right]),
    }
}

fn push_mul(left: Expr, right: Expr) -> Expr {
    match left {
        Expr::Mul(mut v) => {
            v.push(right);
            Expr::Mul(v)
        }
        other => Expr::Mul(vec![other, right]),
    }
}

fn unwrap_assignment_rhs(e: Expr) -> Expr {
    match e {
        Expr::Relation {
            op: RelOp::Eq,
            rhs,
            ..
        } => *rhs,
        Expr::And(mut v) => v.pop().map(unwrap_assignment_rhs).unwrap_or(Expr::zero()),
        other => other,
    }
}

fn expand_top_level_plus_minus(items: Vec<Expr>) -> Vec<Expr> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Expr::PlusMinus(a, b) => {
                out.push(Expr::Add(vec![(*a).clone(), (*b).clone()]));
                out.push(Expr::Add(vec![*a, Expr::Neg(b)]));
            }
            other => out.push(other),
        }
    }
    out
}

fn can_start_implicit_mul(tok: &Token) -> bool {
    matches!(
        tok,
        Token::Number(_)
            | Token::Ident(_)
            | Token::Text(_)
            | Token::Cmd(_)
            | Token::LParen
            | Token::LBrace
            | Token::LFloor
            | Token::LCeil
            | Token::BeginEnv(_)
    )
}

fn is_positive_int_fraction(e: &Expr) -> bool {
    match e {
        Expr::Div(num, den) => {
            matches!(&**num, Expr::Int(a) if a > &BigInt::from(0))
                && matches!(&**den, Expr::Int(b) if b > &BigInt::from(0))
        }
        _ => false,
    }
}

fn is_likely_function_name(name: &str) -> bool {
    matches!(name, "f" | "g" | "h" | "p" | "q" | "F" | "G" | "H" | "P" | "Q" | "W")
}

fn is_known_latex_symbol_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "alpha"
            | "beta"
            | "gamma"
            | "delta"
            | "epsilon"
            | "varepsilon"
            | "zeta"
            | "eta"
            | "theta"
            | "vartheta"
            | "iota"
            | "kappa"
            | "lambda"
            | "mu"
            | "nu"
            | "xi"
            | "rho"
            | "varrho"
            | "sigma"
            | "varsigma"
            | "tau"
            | "upsilon"
            | "phi"
            | "varphi"
            | "chi"
            | "psi"
            | "omega"
            | "Delta"
            | "Theta"
            | "Lambda"
            | "Xi"
            | "Pi"
            | "Sigma"
            | "Upsilon"
            | "Phi"
            | "Psi"
            | "Omega"
            | "ell"
            | "hbar"
            | "aleph"
            | "angle"
            | "triangle"
    )
}

fn cmd_to_func_kind(cmd: &str) -> Option<FuncKind> {
    match cmd {
        "sin" => Some(FuncKind::Sin),
        "cos" => Some(FuncKind::Cos),
        "tan" => Some(FuncKind::Tan),
        "cot" => Some(FuncKind::Cot),
        "sec" => Some(FuncKind::Sec),
        "csc" => Some(FuncKind::Csc),
        "arcsin" | "asin" => Some(FuncKind::Asin),
        "arccos" | "acos" => Some(FuncKind::Acos),
        "arctan" | "atan" => Some(FuncKind::Atan),
        "arccot" | "acot" => Some(FuncKind::Acot),
        "arcsec" | "asec" => Some(FuncKind::Asec),
        "arccsc" | "acsc" => Some(FuncKind::Acsc),
        "sinh" => Some(FuncKind::Sinh),
        "cosh" => Some(FuncKind::Cosh),
        "tanh" => Some(FuncKind::Tanh),
        "coth" => Some(FuncKind::Coth),
        "sech" => Some(FuncKind::Sech),
        "csch" => Some(FuncKind::Csch),
        "arsinh" | "asinh" => Some(FuncKind::Asinh),
        "arcosh" | "acosh" => Some(FuncKind::Acosh),
        "artanh" | "atanh" => Some(FuncKind::Atanh),
        "exp" => Some(FuncKind::Exp),
        "ln" => Some(FuncKind::Ln),
        "abs" => Some(FuncKind::Abs),
        "floor" => Some(FuncKind::Floor),
        "ceil" => Some(FuncKind::Ceil),
        "gcd" => Some(FuncKind::Gcd),
        "lcm" => Some(FuncKind::Lcm),
        "max" => Some(FuncKind::Max),
        "min" => Some(FuncKind::Min),
        "Re" => Some(FuncKind::Re),
        "Im" => Some(FuncKind::Im),
        "arg" => Some(FuncKind::Arg),
        "det" => Some(FuncKind::Det),
        "tr" => Some(FuncKind::Trace),
        "rank" => Some(FuncKind::Rank),
        "sign" | "sgn" => Some(FuncKind::Sign),
        _ => None,
    }
}

fn invert_trig_func(kind: FuncKind) -> Option<FuncKind> {
    match kind {
        FuncKind::Sin => Some(FuncKind::Asin),
        FuncKind::Cos => Some(FuncKind::Acos),
        FuncKind::Tan => Some(FuncKind::Atan),
        FuncKind::Cot => Some(FuncKind::Acot),
        FuncKind::Sec => Some(FuncKind::Asec),
        FuncKind::Csc => Some(FuncKind::Acsc),
        FuncKind::Sinh => Some(FuncKind::Asinh),
        FuncKind::Cosh => Some(FuncKind::Acosh),
        FuncKind::Tanh => Some(FuncKind::Atanh),
        _ => None,
    }
}

fn parse_number_literal(s: &str) -> Result<Expr, ParseError> {
    if s.contains('.') {
        let f = s
            .parse::<f64>()
            .map_err(|_| ParseError::InvalidSyntax(format!("bad float: {}", s)))?;
        Ok(Expr::Float(f, s.to_string()))
    } else {
        let stripped = s.trim_start_matches('0');
        let clean = if stripped.is_empty() { "0" } else { stripped };
        let bi = clean
            .parse::<BigInt>()
            .map_err(|_| ParseError::InvalidSyntax(format!("bad int: {}", s)))?;
        Ok(Expr::Int(bi))
    }
}

/// Quick check whether an endpoint pair `(a, b)` can represent an ordered real interval (`a < b`).
fn is_valid_interval_endpoints(a: &Expr, b: &Expr) -> bool {
    let va = crate::numeric::eval_real_const(a);
    let vb = crate::numeric::eval_real_const(b);
    match (va, vb) {
        (Some(x), Some(y)) => x < y,
        _ => false,
    }
}

/// Detect whether a LaTeX string likely contains complex numbers or matrix ops (mirrors `grader.py::should_treat_as_complex`).
pub fn should_treat_as_complex(latex: &str) -> bool {
    // Fast substring / boundary scan (no regex needed for common path)
    if latex.contains("\\mathbb{C}")
        || latex.contains("\\imath")
        || latex.contains("\\text{i}")
        || latex.contains("\\mathrm{i}")
        || latex.contains("\\det")
        || latex.contains("\\arg{")
        || latex.contains("\\Re{")
        || latex.contains("\\Im{")
        || latex.contains("\\operatorname{Re}")
        || latex.contains("\\operatorname{Im}")
        || latex.contains("\\operatorname{tr}")
        || latex.contains("\\operatorname{rank}")
    {
        return true;
    }
    let bytes = latex.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'i' {
            let prev_alpha = idx > 0 && bytes[idx - 1].is_ascii_alphabetic();
            let next_alpha = idx + 1 < bytes.len() && bytes[idx + 1].is_ascii_alphabetic();
            if !prev_alpha && !next_alpha {
                return true;
            }
        }
    }
    false
}

/// Parse a normalized LaTeX string into an `Expr` under strict safety budgets.
pub fn parse_latex_expr(latex: &str, budget: &BudgetConfig) -> Result<Expr, ParseError> {
    let tokens = tokenize(latex, budget, false)?;
    if tokens.is_empty() {
        return Err(ParseError::UnexpectedEof);
    }
    let complex = should_treat_as_complex(latex);
    let mut parser = Parser::new(&tokens, *budget, complex);
    let expr = parser.parse_top_level()?;
    // Reject leftover garbage tokens (indicates malformed LaTeX that shouldn't silently succeed)
    if parser.pos < tokens.len() {
        return Err(ParseError::UnexpectedToken(format!(
            "trailing token {:?} at {}",
            tokens[parser.pos], parser.pos
        )));
    }
    // Expand top-level `a ± b` into FiniteSet `{a+b, a-b}` (matching `test_yujianll.py`: `\pm 2021 == {-2021, 2021}`)
    Ok(match expr {
        Expr::PlusMinus(a, b) => Expr::FiniteSet(vec![
            Expr::Add(vec![(*a).clone(), (*b).clone()]),
            Expr::Add(vec![*a, Expr::Neg(b)]),
        ]),
        other => other,
    })
}

/// Parse a plain Python-style math expression (e.g. `1/2`, `(1+2)*3`, `2**3`).
pub fn parse_plain_expr(input: &str, budget: &BudgetConfig) -> Result<Expr, ParseError> {
    let tokens = tokenize(input, budget, true)?;
    if tokens.is_empty() {
        return Err(ParseError::UnexpectedEof);
    }
    let mut parser = Parser::new(&tokens, *budget, false);
    let expr = parser.parse_add()?;
    if parser.pos < tokens.len() {
        return Err(ParseError::UnexpectedToken(format!(
            "trailing token {:?}",
            tokens[parser.pos]
        )));
    }
    Ok(expr)
}
