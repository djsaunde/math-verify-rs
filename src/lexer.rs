//! Fast, allocation-light, budget-bounded LaTeX and plain-math tokenizer.

use crate::config::BudgetConfig;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    BudgetExceeded(&'static str),
    UnexpectedToken(String),
    UnexpectedEof,
    InvalidSyntax(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Token {
    /// Raw numeric literal text (integer or decimal, commas stripped for thousands).
    Number(String),
    /// Single-letter variable or multi-letter identifier (from `\text{...}` or plain words).
    Ident(String),
    /// Explicit `\text{...}` content (preserved as single symbol unless stripped).
    Text(String),
    /// LaTeX command without leading backslash, e.g. `frac`, `sqrt`, `sin`, `pi`, `infty`.
    Cmd(String),
    /// Environment markers `\begin{name}` / `\end{name}`.
    BeginEnv(String),
    EndEnv(String),
    /// Matrix row separator `\\`.
    RowSep,
    /// Matrix column separator `&`.
    ColSep,
    /// Explicit set braces `\{` and `\}`.
    LSetBrace,
    RSetBrace,
    /// Grouping braces `{` and `}`.
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LAngle,
    RAngle,
    Pipe,
    LFloor,
    RFloor,
    LCeil,
    RCeil,
    Plus,
    Minus,
    PlusMinus,
    MinusPlus,
    Star,
    Slash,
    Caret,
    Underscore,
    Bang,
    Percent,
    Comma,
    Semicolon,
    Colon,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Approx,
    In,
    Cup,
    Cap,
    SetMinus,
    EmptySet,
    To,
    Degree,
    /// Double-star `**` from plain expressions.
    DoubleStar,
}

/// Multi-letter math words recognized without a leading backslash.
fn match_bare_keyword(s: &str) -> Option<(&'static str, usize)> {
    const KEYWORDS: &[(&str, &str)] = &[
        ("arcsin", "arcsin"),
        ("arccos", "arccos"),
        ("arctan", "arctan"),
        ("arccot", "arccot"),
        ("arcsec", "arcsec"),
        ("arccsc", "arccsc"),
        ("arsinh", "arsinh"),
        ("arcosh", "arcosh"),
        ("artanh", "artanh"),
        ("floor", "floor"),
        ("ceil", "ceil"),
        ("sqrt", "sqrt"),
        ("cbrt", "cbrt"),
        ("sinh", "sinh"),
        ("cosh", "cosh"),
        ("tanh", "tanh"),
        ("coth", "coth"),
        ("sech", "sech"),
        ("csch", "csch"),
        ("sin", "sin"),
        ("cos", "cos"),
        ("tan", "tan"),
        ("cot", "cot"),
        ("sec", "sec"),
        ("csc", "csc"),
        ("exp", "exp"),
        ("log", "log"),
        ("gcd", "gcd"),
        ("lcm", "lcm"),
        ("max", "max"),
        ("min", "min"),
        ("det", "det"),
        ("abs", "abs"),
        ("mod", "mod"),
        ("ln", "ln"),
        ("pi", "pi"),
        ("oo", "infty"),
    ];
    for &(kw, cmd) in KEYWORDS {
        if s.starts_with(kw) {
            // Avoid splitting longer pure-alpha words like "odd" on "oo", or "sinister"
            let after = &s[kw.len()..];
            let next_alpha = after.as_bytes().first().is_some_and(|b| b.is_ascii_alphabetic());
            // For trig/log/sqrt, `sinx` is common in LaTeX so allow single letter after trig/log,
            // EXCEPT for `oo` (must not be followed by alpha), `pi` (can be followed by x like `pix` or `pi r`),
            // `mod`, `max`, `min`, `gcd`, `lcm`, `det`, `abs`, `exp`, `ln`.
            if kw == "oo" && next_alpha {
                continue;
            }
            if matches!(kw, "mod" | "max" | "min" | "gcd" | "lcm" | "det" | "abs") && next_alpha {
                continue;
            }
            return Some((cmd, kw.len()));
        }
    }
    None
}

/// Tokenize a LaTeX or plain-math string under strict byte and token budgets.
pub fn tokenize(input: &str, budget: &BudgetConfig, plain_mode: bool) -> Result<Vec<Token>, ParseError> {
    if input.len() > budget.max_latex_bytes {
        return Err(ParseError::BudgetExceeded("max_latex_bytes"));
    }

    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut tokens = Vec::with_capacity((n / 2).min(budget.max_tokens));
    let mut i = 0usize;
    let mut paren_bracket_depth: usize = 0;
    // Track whether each open `(` belongs to a function call (`max(1,200)`) so plain mode
    // never merges function arguments into thousands-separated numbers!
    let mut paren_is_func_stack: Vec<bool> = Vec::new();
    let mut func_arg_depth: usize = 0;
    // Lazy O(n) brace-matching table + standalone-'i' prefix sums so repeated wrappers stay strictly O(n)
    let mut brace_table: Option<Vec<usize>> = None;
    let mut standalone_i_prefix: Option<Vec<usize>> = None;
    let find_brace = |open: usize, brace_table: &mut Option<Vec<usize>>| -> Option<usize> {
        if n <= 64 {
            return crate::normalizer::find_matching_brace(bytes, open, n);
        }
        let tbl = brace_table.get_or_insert_with(|| {
            let mut t = vec![usize::MAX; n];
            let mut stack = Vec::new();
            let mut k = 0;
            while k < n {
                match bytes[k] {
                    b'\\' => {
                        k += 2;
                        continue;
                    }
                    b'{' => stack.push(k),
                    b'}' => {
                        if let Some(op) = stack.pop() {
                            t[op] = k;
                        }
                    }
                    _ => {}
                }
                k += 1;
            }
            t
        });
        let c = *tbl.get(open)?;
        if c == usize::MAX { None } else { Some(c) }
    };

    macro_rules! push_tok {
        ($tok:expr) => {{
            if tokens.len() >= budget.max_tokens {
                return Err(ParseError::BudgetExceeded("max_tokens"));
            }
            tokens.push($tok);
        }};
    }

    while i < n {
        let b = bytes[i];

        // Skip ASCII whitespace
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // Backslash commands
        if b == b'\\' {
            if i + 1 >= n {
                i += 1;
                continue;
            }
            let next = bytes[i + 1];
            match next {
                b'\\' => {
                    push_tok!(Token::RowSep);
                    i += 2;
                    continue;
                }
                b'{' => {
                    paren_bracket_depth += 1;
                    push_tok!(Token::LSetBrace);
                    i += 2;
                    continue;
                }
                b'}' => {
                    paren_bracket_depth = paren_bracket_depth.saturating_sub(1);
                    push_tok!(Token::RSetBrace);
                    i += 2;
                    continue;
                }
                b'%' => {
                    push_tok!(Token::Percent);
                    i += 2;
                    continue;
                }
                b'|' => {
                    push_tok!(Token::Pipe);
                    i += 2;
                    continue;
                }
                b',' | b';' | b':' | b'!' | b' ' => {
                    // Spacing commands
                    i += 2;
                    continue;
                }
                b'[' => {
                    push_tok!(Token::LBracket);
                    i += 2;
                    continue;
                }
                b']' => {
                    push_tok!(Token::RBracket);
                    i += 2;
                    continue;
                }
                c if c.is_ascii_alphabetic() => {
                    let start = i + 1;
                    let mut end = start;
                    while end < n && bytes[end].is_ascii_alphabetic() {
                        end += 1;
                    }
                    let cmd = &input[start..end];
                    i = end;

                    // Handle special environments & wrappers
                    match cmd {
                        "begin" | "end" => {
                            let is_begin = cmd == "begin";
                            while i < n && bytes[i].is_ascii_whitespace() {
                                i += 1;
                            }
                            if i < n && bytes[i] == b'{' {
                                if let Some(close) = find_brace(i, &mut brace_table) {
                                    let env_name = input[i + 1..close].trim().to_string();
                                    i = close + 1;
                                    // For `\begin{array}{cc}`, skip the column spec `{cc}`
                                    if is_begin && env_name == "array" {
                                        while i < n && bytes[i].is_ascii_whitespace() {
                                            i += 1;
                                        }
                                        if i < n && bytes[i] == b'{' {
                                            if let Some(close2) = find_brace(i, &mut brace_table) {
                                                i = close2 + 1;
                                            }
                                        }
                                    }
                                    if is_begin {
                                        push_tok!(Token::BeginEnv(env_name));
                                    } else {
                                        push_tok!(Token::EndEnv(env_name));
                                    }
                                    continue;
                                }
                            }
                            continue;
                        }
                        "text" | "mathrm" | "textrm" | "textbf" | "textit" | "textnormal" | "mbox" => {
                            // Extract balanced `{...}` content
                            while i < n && bytes[i].is_ascii_whitespace() {
                                i += 1;
                            }
                            if i < n && bytes[i] == b'{' {
                                if let Some(close) = find_brace(i, &mut brace_table) {
                                    let inner = input[i + 1..close].trim();
                                    i = close + 1;
                                    if !inner.is_empty() {
                                        // Recognize operator words inside \text{...} like \text{Re}, \text{Im}
                                        match inner {
                                            "Re" => push_tok!(Token::Cmd("Re".into())),
                                            "Im" => push_tok!(Token::Cmd("Im".into())),
                                            "rank" => push_tok!(Token::Cmd("rank".into())),
                                            "tr" => push_tok!(Token::Cmd("tr".into())),
                                            "sign" | "sgn" => push_tok!(Token::Cmd("sign".into())),
                                            s if s.eq_ignore_ascii_case("and")
                                                || s.eq_ignore_ascii_case("or") =>
                                            {
                                                push_tok!(Token::Comma)
                                            }
                                            "e" => push_tok!(Token::Ident("e".into())),
                                            "i" => push_tok!(Token::Cmd("i".into())),
                                            _ => {
                                                // Strip wrapping parens like `\text{(C)}` -> `C`
                                                let cleaned = if inner.starts_with('(')
                                                    && inner.ends_with(')')
                                                    && inner.len() >= 3
                                                    && inner[1..inner.len() - 1]
                                                        .chars()
                                                        .all(|c| c.is_alphanumeric())
                                                {
                                                    &inner[1..inner.len() - 1]
                                                } else {
                                                    inner
                                                };
                                                // If `\text{(113) }` or `\text{127}` contains a pure number, emit as Token::Number
                                                // (fixes AIME 2024 official solutions like `\boxed{\text{(113) }}`)!
                                                let num_candidate = cleaned.strip_prefix('-').unwrap_or(cleaned);
                                                let is_pure_num = !num_candidate.is_empty()
                                                    && num_candidate.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                                                    && num_candidate.bytes().filter(|&b| b == b'.').count() <= 1
                                                    && num_candidate.bytes().any(|b| b.is_ascii_digit());
                                                if is_pure_num {
                                                    if cleaned.starts_with('-') {
                                                        push_tok!(Token::Minus);
                                                    }
                                                    push_tok!(Token::Number(num_candidate.to_string()));
                                                } else {
                                                    push_tok!(Token::Text(cleaned.to_string()));
                                                }
                                            }
                                        }
                                    }
                                    continue;
                                }
                            }
                            continue;
                        }
                        "operatorname" => {
                            while i < n && bytes[i].is_ascii_whitespace() {
                                i += 1;
                            }
                            if i < n && bytes[i] == b'{' {
                                if let Some(close) = find_brace(i, &mut brace_table) {
                                    let inner = input[i + 1..close].trim();
                                    i = close + 1;
                                    push_tok!(Token::Cmd(inner.to_string()));
                                    continue;
                                }
                            }
                            continue;
                        }
                        "overline" | "bar" => {
                            // Preserve complex conjugation (`\overline{i}`, `\overline{1+2i}`) while
                            // keeping non-complex styling (`\overline{AB}`, `\bar{x}`) transparent.
                            let mut probe = i;
                            while probe < n && bytes[probe].is_ascii_whitespace() {
                                probe += 1;
                            }
                            let is_complex_conj = if probe < n && bytes[probe] == b'{' {
                                if let Some(close) = find_brace(probe, &mut brace_table) {
                                    if n <= 64 {
                                        let b_in = &bytes[probe + 1..close];
                                        let mut has_standalone_i = false;
                                        for (idx, &ch) in b_in.iter().enumerate() {
                                            if ch == b'i' {
                                                let prev_alpha =
                                                    idx > 0 && b_in[idx - 1].is_ascii_alphabetic();
                                                let next_alpha = idx + 1 < b_in.len()
                                                    && b_in[idx + 1].is_ascii_alphabetic();
                                                if !prev_alpha && !next_alpha {
                                                    has_standalone_i = true;
                                                    break;
                                                }
                                            }
                                        }
                                        has_standalone_i
                                    } else {
                                        let pref = standalone_i_prefix.get_or_insert_with(|| {
                                            let mut p = vec![0usize; n + 1];
                                            for idx in 0..n {
                                                let hit = bytes[idx] == b'i'
                                                    && !(idx > 0
                                                        && bytes[idx - 1].is_ascii_alphabetic())
                                                    && !(idx + 1 < n
                                                        && bytes[idx + 1].is_ascii_alphabetic());
                                                p[idx + 1] = p[idx] + usize::from(hit);
                                            }
                                            p
                                        });
                                        pref[close] > pref[probe + 1]
                                    }
                                } else {
                                    false
                                }
                            } else {
                                probe < n
                                    && bytes[probe] == b'i'
                                    && !(probe + 1 < n && bytes[probe + 1].is_ascii_alphabetic())
                            };
                            if is_complex_conj {
                                push_tok!(Token::Cmd("conjugate".into()));
                            }
                            continue;
                        }
                        "mathbf" | "mathit" | "mathcal" | "mathbb" | "hat"
                        | "vec" | "overrightarrow" | "tilde" | "boldsymbol" | "rm" | "bf" | "it" => {
                            // Pure styling wrappers — unwrap inner content transparently
                            continue;
                        }
                        "left" | "right" | "mleft" | "mright" | "big" | "Big" | "bigg" | "Bigg"
                        | "bigl" | "bigr" | "Bigl" | "Bigr" | "biggl" | "biggr" | "limits"
                        | "nolimits" | "textstyle" | "scriptstyle" | "displaystyle" | "quad"
                        | "qquad" | "enspace" | "thinspace" => {
                            continue;
                        }
                        "hspace" | "phantom" => {
                            // Consume mandatory `{...}` argument so `\phantom{3}` doesn't leave `3` in the math!
                            while i < n && bytes[i].is_ascii_whitespace() {
                                i += 1;
                            }
                            if i < n && bytes[i] == b'{' {
                                if let Some(close) = find_brace(i, &mut brace_table) {
                                    i = close + 1;
                                }
                            }
                            continue;
                        }
                        "cdot" | "times" | "ast" => push_tok!(Token::Star),
                        "div" => push_tok!(Token::Slash),
                        "pm" => push_tok!(Token::PlusMinus),
                        "mp" => push_tok!(Token::MinusPlus),
                        "le" | "leq" | "leqslant" => push_tok!(Token::Le),
                        "ge" | "geq" | "geqslant" => push_tok!(Token::Ge),
                        "lt" => push_tok!(Token::Lt),
                        "gt" => push_tok!(Token::Gt),
                        "ne" | "neq" => push_tok!(Token::Ne),
                        "approx" | "simeq" | "sim" => push_tok!(Token::Approx),
                        "equiv" => push_tok!(Token::Eq),
                        "in" => push_tok!(Token::In),
                        "cup" | "bigcup" => push_tok!(Token::Cup),
                        "cap" | "bigcap" => push_tok!(Token::Cap),
                        "setminus" => push_tok!(Token::SetMinus),
                        "emptyset" | "varnothing" => push_tok!(Token::EmptySet),
                        "to" | "rightarrow" => push_tok!(Token::To),
                        "circ" => push_tok!(Token::Degree),
                        "lfloor" => push_tok!(Token::LFloor),
                        "rfloor" => push_tok!(Token::RFloor),
                        "lceil" => push_tok!(Token::LCeil),
                        "rceil" => push_tok!(Token::RCeil),
                        "lvert" | "rvert" | "vert" | "mid" => push_tok!(Token::Pipe),
                        "langle" => push_tok!(Token::LAngle),
                        "rangle" => push_tok!(Token::RAngle),
                        "lbrace" => {
                            paren_bracket_depth += 1;
                            push_tok!(Token::LSetBrace);
                        }
                        "rbrace" => {
                            paren_bracket_depth = paren_bracket_depth.saturating_sub(1);
                            push_tok!(Token::RSetBrace);
                        }
                        "lbrack" => {
                            paren_bracket_depth += 1;
                            push_tok!(Token::LBracket);
                        }
                        "rbrack" => {
                            paren_bracket_depth = paren_bracket_depth.saturating_sub(1);
                            push_tok!(Token::RBracket);
                        }
                        "dfrac" | "tfrac" | "cfrac" => push_tok!(Token::Cmd("frac".into())),
                        "dbinom" | "tbinom" => push_tok!(Token::Cmd("binom".into())),
                        "imath" => push_tok!(Token::Cmd("i".into())),
                        "top" => push_tok!(Token::Cmd("top".into())),
                        "partial" => push_tok!(Token::Cmd("partial".into())),
                        "dots" | "ldots" | "cdots" | "dotsm" => {
                            // Ignored ellipsis in expressions
                            continue;
                        }
                        _ => {
                            // Handle glued `\quadx` if somehow missed by normalizer
                            if let Some(rest) = cmd.strip_prefix("quad") {
                                if !rest.is_empty() {
                                    for ch in rest.chars() {
                                        push_tok!(Token::Ident(ch.to_string()));
                                    }
                                    continue;
                                }
                            }
                            push_tok!(Token::Cmd(cmd.to_string()));
                        }
                    }
                    continue;
                }
                _ => {
                    // Unknown escaped punctuation — skip backslash
                    i += 1;
                    continue;
                }
            }
        }

        // Numbers (including thousands separators `14,916` without spaces, and decimals `10.5` / `.5`)
        if b.is_ascii_digit() || (b == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            let mut num = String::new();
            let mut has_dot = false;

            if b == b'.' {
                has_dot = true;
                num.push_str("0.");
                i += 1;
            }

            while i < n {
                if bytes[i].is_ascii_digit() {
                    num.push(bytes[i] as char);
                    i += 1;
                } else if !has_dot && bytes[i] == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit() {
                    has_dot = true;
                    num.push('.');
                    i += 1;
                } else if !has_dot
                    && ((plain_mode && func_arg_depth == 0) || paren_bracket_depth == 0)
                    && bytes[i] == b','
                    && i + 3 < n
                    && bytes[i + 1].is_ascii_digit()
                    && bytes[i + 2].is_ascii_digit()
                    && bytes[i + 3].is_ascii_digit()
                    && !(i + 4 < n && bytes[i + 4].is_ascii_digit())
                    && (i - start <= 3 || num.len() >= 4)
                {
                    // Thousands separator without space: `14,916` or `11,111,111,100`
                    num.push(bytes[i + 1] as char);
                    num.push(bytes[i + 2] as char);
                    num.push(bytes[i + 3] as char);
                    i += 4;
                } else {
                    break;
                }
            }

            // Optional scientific notation exponent (e.g., `1.5e-3`, `6.02e23`, `1E5`).
            // In LaTeX mode, guard against `2e-1` (meaning `2 * E - 1`): require either
            // plain_mode, uppercase `E`, a decimal point in mantissa, `+` sign, or `e` directly followed by digits.
            if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                let is_upper_e = bytes[i] == b'E';
                let mut exp_pos = i + 1;
                let mut exp_sign: Option<u8> = None;
                if exp_pos < n && (bytes[exp_pos] == b'+' || bytes[exp_pos] == b'-') {
                    exp_sign = Some(bytes[exp_pos]);
                    exp_pos += 1;
                }
                let has_exp_digits = exp_pos < n && bytes[exp_pos].is_ascii_digit();
                let allow_sci = plain_mode
                    || is_upper_e
                    || has_dot
                    || exp_sign != Some(b'-');
                if has_exp_digits && allow_sci {
                    num.push(bytes[i] as char);
                    if let Some(sgn) = exp_sign {
                        num.push(sgn as char);
                    }
                    i = exp_pos;
                    while i < n && bytes[i].is_ascii_digit() {
                        num.push(bytes[i] as char);
                        i += 1;
                    }
                }
            }

            // Optional trailing dot like `3.` -> ignore trailing dot (sentence punctuation)
            push_tok!(Token::Number(num));
            continue;
        }

        // ASCII letters
        if b.is_ascii_alphabetic() {
            if let Some((kw_cmd, len)) = match_bare_keyword(&input[i..]) {
                push_tok!(Token::Cmd(kw_cmd.to_string()));
                i += len;
                continue;
            }
            if plain_mode {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                while i < n && bytes[i] == b'\'' {
                    i += 1;
                }
                push_tok!(Token::Ident(input[start..i].to_string()));
            } else {
                // LaTeX math mode: each ASCII letter is an individual variable token (with optional primes `f'`, `f''`)
                let mut name = String::with_capacity(2);
                name.push(b as char);
                i += 1;
                while i < n && bytes[i] == b'\'' {
                    name.push('\'');
                    i += 1;
                }
                push_tok!(Token::Ident(name));
            }
            continue;
        }

        // Multi-char ASCII operators & single-char punctuation
        match b {
            b'+' => {
                push_tok!(Token::Plus);
                i += 1;
            }
            b'-' => {
                if i + 1 < n && bytes[i + 1] == b'>' {
                    push_tok!(Token::To);
                    i += 2;
                } else {
                    push_tok!(Token::Minus);
                    i += 1;
                }
            }
            b'*' => {
                if i + 1 < n && bytes[i + 1] == b'*' {
                    push_tok!(Token::DoubleStar);
                    i += 2;
                } else {
                    push_tok!(Token::Star);
                    i += 1;
                }
            }
            b'/' => {
                push_tok!(Token::Slash);
                i += 1;
            }
            b'^' => {
                push_tok!(Token::Caret);
                i += 1;
            }
            b'_' => {
                push_tok!(Token::Underscore);
                i += 1;
            }
            b'!' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    push_tok!(Token::Ne);
                    i += 2;
                } else {
                    push_tok!(Token::Bang);
                    i += 1;
                }
            }
            b'%' => {
                push_tok!(Token::Percent);
                i += 1;
            }
            b'(' => {
                // Only disable thousands merging inside multi-argument function calls (`max(1,200)`, `f(1,200)`),
                // preserving thousands grouping in unary functions like `abs(1,200)`!
                let is_func_call = match tokens.last() {
                    Some(Token::Cmd(c)) => {
                        matches!(c.as_str(), "max" | "min" | "gcd" | "lcm" | "binom" | "log")
                    }
                    Some(Token::Ident(_)) => true,
                    _ => false,
                };
                paren_is_func_stack.push(is_func_call);
                if is_func_call {
                    func_arg_depth += 1;
                }
                paren_bracket_depth += 1;
                push_tok!(Token::LParen);
                i += 1;
            }
            b')' => {
                if paren_is_func_stack.pop() == Some(true) {
                    func_arg_depth = func_arg_depth.saturating_sub(1);
                }
                paren_bracket_depth = paren_bracket_depth.saturating_sub(1);
                push_tok!(Token::RParen);
                i += 1;
            }
            b'[' => {
                paren_bracket_depth += 1;
                push_tok!(Token::LBracket);
                i += 1;
            }
            b']' => {
                paren_bracket_depth = paren_bracket_depth.saturating_sub(1);
                push_tok!(Token::RBracket);
                i += 1;
            }
            b'{' => {
                push_tok!(Token::LBrace);
                i += 1;
            }
            b'}' => {
                push_tok!(Token::RBrace);
                i += 1;
            }
            b'|' => {
                push_tok!(Token::Pipe);
                i += 1;
            }
            b',' => {
                push_tok!(Token::Comma);
                i += 1;
            }
            b';' => {
                push_tok!(Token::Semicolon);
                i += 1;
            }
            b':' => {
                push_tok!(Token::Colon);
                i += 1;
            }
            b'&' => {
                push_tok!(Token::ColSep);
                i += 1;
            }
            b'=' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    push_tok!(Token::Eq);
                    i += 2;
                } else {
                    push_tok!(Token::Eq);
                    i += 1;
                }
            }
            b'<' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    push_tok!(Token::Le);
                    i += 2;
                } else {
                    push_tok!(Token::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    push_tok!(Token::Ge);
                    i += 2;
                } else {
                    push_tok!(Token::Gt);
                    i += 1;
                }
            }
            b'.' => {
                // Standalone period (sentence punctuation inside math like `$90^\circ.$`) — skip
                i += 1;
            }
            b'~' => {
                i += 1;
            }
            _ => {
                // Handle UTF-8 math symbols
                let ch = input[i..].chars().next().unwrap();
                i += ch.len_utf8();
                match ch {
                    '−' | '–' | '—' => push_tok!(Token::Minus),
                    '×' | '·' => push_tok!(Token::Star),
                    '÷' | '\u{2215}' | '\u{2044}' => push_tok!(Token::Slash),
                    '±' => push_tok!(Token::PlusMinus),
                    '∓' => push_tok!(Token::MinusPlus),
                    '≤' => push_tok!(Token::Le),
                    '≥' => push_tok!(Token::Ge),
                    '≠' => push_tok!(Token::Ne),
                    '≈' => push_tok!(Token::Approx),
                    '∞' => push_tok!(Token::Cmd("infty".into())),
                    'π' => push_tok!(Token::Cmd("pi".into())),
                    '∪' => push_tok!(Token::Cup),
                    '∩' => push_tok!(Token::Cap),
                    '∅' => push_tok!(Token::EmptySet),
                    '∈' => push_tok!(Token::In),
                    '°' => push_tok!(Token::Degree),
                    '√' => push_tok!(Token::Cmd("sqrt".into())),
                    '⟨' => push_tok!(Token::LAngle),
                    '⟩' => push_tok!(Token::RAngle),
                    '⌊' => push_tok!(Token::LFloor),
                    '⌋' => push_tok!(Token::RFloor),
                    '⌈' => push_tok!(Token::LCeil),
                    '⌉' => push_tok!(Token::RCeil),
                    '⁻' | '⁺' | '⁰' | '¹' | '²' | '³' | '⁴' | '⁵' | '⁶' | '⁷' | '⁸' | '⁹' => {
                        let sup_digit = |c: char| -> Option<char> {
                            match c {
                                '⁰' => Some('0'),
                                '¹' => Some('1'),
                                '²' => Some('2'),
                                '³' => Some('3'),
                                '⁴' => Some('4'),
                                '⁵' => Some('5'),
                                '⁶' => Some('6'),
                                '⁷' => Some('7'),
                                '⁸' => Some('8'),
                                '⁹' => Some('9'),
                                _ => None,
                            }
                        };
                        let is_neg = ch == '⁻';
                        let mut digits = String::new();
                        if let Some(d) = sup_digit(ch) {
                            digits.push(d);
                        }
                        while i < n {
                            if let Some(next_ch) = input[i..].chars().next() {
                                if let Some(d) = sup_digit(next_ch) {
                                    digits.push(d);
                                    i += next_ch.len_utf8();
                                    continue;
                                }
                            }
                            break;
                        }
                        if !digits.is_empty() {
                            push_tok!(Token::Caret);
                            if is_neg {
                                push_tok!(Token::LBrace);
                                push_tok!(Token::Minus);
                                push_tok!(Token::Number(digits));
                                push_tok!(Token::RBrace);
                            } else {
                                push_tok!(Token::Number(digits));
                            }
                        }
                    }
                    c if c.is_alphabetic() => push_tok!(Token::Ident(c.to_string())),
                    _ => {}
                }
            }
        }
    }

    Ok(tokens)
}
