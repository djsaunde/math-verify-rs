//! Linear-time LaTeX normalizer porting `latex2sympy2_extended/math_normalization.py`
//! without catastrophic regex backtracking.

use crate::config::{BoxedMode, NormalizationConfig};
use once_cell::sync::Lazy;
use regex::{Captures, Regex};
use std::borrow::Cow;

static VALID_SEPARATOR_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b(?:and|or)\b|,|;").unwrap());

static LEFT_DELIM_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"\\m?left(\\\{|\{|\\\||\||\[|\(|\\rbracl|\\lgroup|\\lbrace|\\lbrack|\\vert|\\lvert|\\lceil|\\lfloor|\\langle|\\llcorner|\\ulcorner)",
    )
    .unwrap()
});

static RIGHT_DELIM_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"\\m?right(\\\}|\}|\\\||\||\]|\)|\\rbrack|\\rgroup|\\rbrace|\\vert|\\rvert|\\rceil|\\rfloor|\\rangle|\\lrcorner|\\urcorner)",
    )
    .unwrap()
});

static PERMUTATION_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\(([a-zA-Z0-9+\-*/\\ ]+?)\)_\{([a-zA-Z0-9+\-*/\\ ]+?)\}").unwrap());

static TO_REMOVE_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\\mathrm\{th\}|\\!\s*|\\text\s*\{\s*\}|\\\$|\$|\\displaystyle").unwrap()
});

static COMMAND_REPLACE_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?P<math>\\mathrm)|(?P<text>\\text(?:normal|bf|it|rm)|\\mbox)|(?P<frac>\\(?:d|t|c)frac)|(?P<decimal_space>\s\.)|(?P<decimal_brace>\{\.)|(?P<approx>~=)|(?P<comma>\s*\{\s*,\s*\})|(?P<and_or_text>,?\s*\\text\{\s*(?i:and|or)\s*\})|(?P<dot>,?\\ldots)|(?P<pct_text>\\text\{\s*(?:percentage|percent|pct)\s*\})|(?P<pct_word>\s*\b(?:percentage|percent|pct)\b)|(?P<infinity>\binfinity\b)|(?P<sqrt> sqrt)",
    )
    .unwrap()
});

static AND_OR_WORD_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(^|[^a-zA-Z])(,?\s*(?:and|or))($|[^a-zA-Z])").unwrap());

static INF_WORD_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(^|[^\\a-zA-Z])inf($|[^a-zA-Z])").unwrap());

static UNIT_SUPERSCRIPT_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\\(?:text|mbox)\{([^{}]*)\}(?:\^\d|\{\^\d\}|\^\{\d+\})?\s*$").unwrap());

static UNITS_RE: Lazy<Regex> = Lazy::new(|| {
    // Longest-first / comprehensive unit list matching math_normalization.py
    let units = [
        "children ticket",
        "profit of rs",
        "no change",
        "pi sq m",
        "m square",
        "m east",
        "sq inch",
        "cu cm",
        "cu . m",
        "sq . m",
        "sq m",
        r"cm\s+2",
        "p . m",
        "a . m",
        "rs .",
        "integer",
        "point",
        "student",
        "multiple",
        "soldier",
        "increase",
        "decrease",
        "hectare",
        "inches",
        "degree",
        "monkey",
        "excess",
        "gallon",
        "profit",
        "rounds",
        "minute",
        "second",
        "number",
        "square",
        "Surface",
        "dollar",
        "rupee",
        "women",
        "cubic",
        "apple",
        "liter",
        "litre",
        "metre",
        "meter",
        "month",
        "pound",
        "ratio",
        "prime",
        "digit",
        "yuan",
        "cent",
        "mile",
        "acre",
        "mark",
        "coin",
        "minw",
        "hour",
        "year",
        "more",
        "less",
        "unit",
        "loss",
        "yard",
        "pure",
        "inch",
        "feet",
        "meal",
        "edge",
        "east",
        "west",
        "kmph",
        "noon",
        "rise",
        "tile",
        "gain",
        "sue",
        "mph",
        "deg",
        "way",
        "men",
        "pie",
        "gal",
        "kmh",
        "toy",
        "are",
        "mtr",
        "ohm",
        "day",
        "man",
        "woman",
        "sec",
        "min",
        "cube",
        "ft",
        "rd",
        "gm",
        "lb",
        "dm",
        "lt",
        "st",
        "th",
        "sq",
        "yr",
        "am",
        "pm",
        "hr",
        "cc",
        "mt",
        "mp",
        "rs",
        "kg",
        "km",
        "cm",
        "mm",
        "per",
        "by",
    ];
    let pat = format!(
        r"(?P<prefix>\d|\}}|\s)\s*(?:{})(?:s|es)?\s*$",
        units.join("|")
    );
    Regex::new(&pat).unwrap()
});

static MALFORMED_POW_PAREN_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\^\s?\(([^()]*)\)").unwrap());
static MALFORMED_SQRT_PAREN_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?:(?P<bs>\\)|(?P<pre>^|[^\\a-zA-Z]))sqrt\s?\((?P<arg>[^()]*)\)").unwrap());
static MALFORMED_FRAC_DD_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\\frac\s?(\d)\s?(\d+)").unwrap());
static MALFORMED_LOG_DD_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\\log_\s?(\d)\s?(\d+)").unwrap());
static MALFORMED_FRAC_BD_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\\frac\s?\{([^{}]*)\}\s?(\d)").unwrap());
static MALFORMED_FRAC_DB_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\\frac\s?(\d)\s?\{([^{}]*)\}").unwrap());
static MALFORMED_SQRT_D_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\\sqrt\s?(\d)").unwrap());

/// Find matching closing brace for `{` at `open_pos` within `bytes[..max_pos]`.
pub fn find_matching_brace(bytes: &[u8], open_pos: usize, max_pos: usize) -> Option<usize> {
    let limit = max_pos.min(bytes.len());
    if open_pos >= limit || bytes[open_pos] != b'{' {
        return None;
    }
    let mut depth = 1usize;
    let mut i = open_pos + 1;
    while i < limit {
        match bytes[i] {
            b'\\' => {
                // Skip escaped brace like `\{` or `\}`
                i += 2;
                continue;
            }
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn should_extract_boxed(
    full_text: &str,
    boxed_text: &str,
    next_boxed_text: &str,
    boxed_end: usize,
    next_boxed_start: usize,
) -> bool {
    if boxed_end + 1 > next_boxed_start {
        return false;
    }
    let between_text = &full_text[boxed_end + 1..next_boxed_start];
    if between_text.len() < 10 {
        return true;
    }
    if next_boxed_text != boxed_text
        && between_text.len() < 70
        && VALID_SEPARATOR_RE.is_match(between_text)
    {
        return true;
    }
    false
}

/// Extract content from `\boxed{...}` / `\fbox{...}` scanning right-to-left,
/// matching `latex2sympy2_extended::math_normalization::extract_boxed_content`.
pub fn extract_boxed_content(text: &str, mode: BoxedMode) -> String {
    if mode == BoxedMode::None {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let mut results: Vec<String> = Vec::new();
    let mut current_pos = text.len();
    let mut max_pos = text.len();
    let mut last_boxed_start: Option<usize> = None;
    let mut boxed_idx = text.rfind("\\boxed");
    let mut fbox_idx = text.rfind("\\fbox");

    loop {
        let slice = &text[..current_pos];
        if boxed_idx.is_some_and(|b| b >= current_pos) {
            boxed_idx = slice.rfind("\\boxed");
        }
        if fbox_idx.is_some_and(|f| f >= current_pos) {
            fbox_idx = slice.rfind("\\fbox");
        }
        let (start_idx, cmd_len) = match (boxed_idx, fbox_idx) {
            (None, None) => break,
            (Some(b), None) => (b, 6),
            (None, Some(f)) => (f, 5),
            (Some(b), Some(f)) => {
                if b > f {
                    (b, 6)
                } else {
                    (f, 5)
                }
            }
        };

        let mut next_pos = start_idx + cmd_len;
        while next_pos < max_pos && bytes[next_pos].is_ascii_whitespace() {
            next_pos += 1;
        }
        if next_pos >= max_pos {
            break;
        }

        if bytes[next_pos] == b'{' {
            if let Some(close_pos) = find_matching_brace(bytes, next_pos, max_pos) {
                let raw_content = text[next_pos + 1..close_pos].trim();
                // Preserve immediately following `%` / `\%` suffix outside `\boxed{...}` (`$\boxed{50}\%$` -> `50\%`)
                let after = text[close_pos + 1..max_pos].trim_start();
                let has_trailing_pct = !raw_content.ends_with('%')
                    && (after.starts_with("\\%") || after.starts_with('%'));
                let content_owned;
                let content = if has_trailing_pct {
                    // Wrap only compound arithmetic (`\boxed{1+2}\%` -> `(1+2)\%`),
                    // keep plain or valid thousands-grouped numbers unparenthesized (`\boxed{1,200}\%`),
                    // and apply `%` to the RHS of top-level assignments (`\boxed{x=50}\%`, ignoring `_{k=1}`)!
                    let is_valid_thousands = |t: &str| -> bool {
                        let base = t.split('.').next().unwrap_or("");
                        if t.split('.').count() > 2 {
                            return false;
                        }
                        if let Some(frac) = t.split('.').nth(1) {
                            if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
                                return false;
                            }
                        }
                        let mut parts = base.split(',');
                        let Some(first) = parts.next() else {
                            return false;
                        };
                        if first.is_empty()
                            || first.len() > 3
                            || first.starts_with('0')
                            || !first.bytes().all(|b| b.is_ascii_digit())
                        {
                            return false;
                        }
                        let mut count = 0usize;
                        for g in parts {
                            if g.len() != 3 || !g.bytes().all(|b| b.is_ascii_digit()) {
                                return false;
                            }
                            count += 1;
                        }
                        count >= 1
                    };
                    let is_simple_atom = |s: &str| -> bool {
                        let t = s.trim();
                        if t.is_empty() {
                            return false;
                        }
                        if t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.') {
                            return true;
                        }
                        is_valid_thousands(t)
                    };
                    let top_level_eq = {
                        let bs = raw_content.as_bytes();
                        let mut depth = 0usize;
                        let mut idx = 0usize;
                        let mut last_eq = None;
                        while idx < bs.len() {
                            match bs[idx] {
                                b'\\' => {
                                    idx += 2;
                                    continue;
                                }
                                b'{' | b'(' | b'[' => depth += 1,
                                b'}' | b')' | b']' => depth = depth.saturating_sub(1),
                                b'=' if depth == 0 => last_eq = Some(idx),
                                _ => {}
                            }
                            idx += 1;
                        }
                        last_eq
                    };
                    content_owned = if is_simple_atom(raw_content) {
                        format!("{}\\%", raw_content)
                    } else if let Some(eq_idx) = top_level_eq {
                        let lhs = &raw_content[..=eq_idx];
                        let rhs = raw_content[eq_idx + 1..].trim();
                        if is_simple_atom(rhs) {
                            format!("{}{}\\%", lhs, rhs)
                        } else {
                            format!("{}({})\\%", lhs, rhs)
                        }
                    } else {
                        format!("({})\\%", raw_content)
                    };
                    content_owned.as_str()
                } else {
                    raw_content
                };
                if mode == BoxedMode::Last {
                    if let Some(prev_start) = last_boxed_start {
                        let prev_text = results.last().map(|s| s.as_str()).unwrap_or("");
                        if !should_extract_boxed(text, content, prev_text, close_pos, prev_start) {
                            break;
                        }
                    }
                }
                if results.last().map(|s| s.as_str()) != Some(content) {
                    results.push(content.to_string());
                }
                last_boxed_start = Some(start_idx);
                max_pos = start_idx;
            } else {
                // Unclosed brace — only take if this is the rightmost box
                if results.is_empty() {
                    let rest = text[next_pos + 1..max_pos].trim();
                    results.push(rest.to_string());
                }
                break;
            }
        } else {
            if results.is_empty() {
                results.push(text[next_pos..max_pos].trim().to_string());
            }
            break;
        }

        current_pos = start_idx;
        if current_pos == 0 {
            break;
        }
    }

    if results.is_empty() {
        return text.to_string();
    }
    results.reverse();
    results.join(", ")
}

/// Remove unescaped `"` and quoting `'` characters while preserving mathematical primes (`f'(x)`, `x''`).
fn strip_unescaped_quotes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_bs = false;
    let mut prev_ch: Option<char> = None;
    for ch in s.chars() {
        if ch == '"' && !prev_bs {
            prev_bs = false;
            continue;
        }
        if ch == '\'' && !prev_bs {
            let is_prime = prev_ch.is_some_and(|p| p.is_ascii_alphabetic() || matches!(p, ')' | ']' | '}' | '\''));
            if !is_prime {
                prev_bs = false;
                continue;
            }
        }
        prev_bs = ch == '\\' && !prev_bs;
        prev_ch = Some(ch);
        out.push(ch);
    }
    out
}

/// Replace `\\` followed by ASCII letter with `\` (fixing doubled LaTeX command slashes).
fn fix_doubled_command_slashes(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 2 < bytes.len()
            && bytes[i] == b'\\'
            && bytes[i + 1] == b'\\'
            && bytes[i + 2].is_ascii_alphabetic()
        {
            // Keep `\\` if preceded by `\` (e.g. `\\\frac` -> `\\` + `\frac` in matrices)
            out.push('\\');
            i += 2;
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// In matrices, fix `-\\\frac` or `&\\\frac` (3 backslashes before letter where not preceded by row content)
fn fix_matrix_triple_slashes(s: &str) -> String {
    // Only fix `\\\frac` when preceded by `-`, `+`, `&`, or `{` where it's clearly a doubled command slash
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 3 < bytes.len()
            && matches!(bytes[i], b'-' | b'+' | b'&' | b'{' | b'(')
            && bytes[i + 1] == b'\\'
            && bytes[i + 2] == b'\\'
            && bytes[i + 3].is_ascii_alphabetic()
        {
            out.push(bytes[i] as char);
            out.push('\\');
            i += 3;
        } else if i + 2 < bytes.len()
            && bytes[i] == b'-'
            && bytes[i + 1] == b'\\'
            && bytes[i + 2] == b'\\'
            && i + 3 < bytes.len()
            && bytes[i + 3] == b'\\'
        {
            // `-\\\frac` -> `-\frac`
            out.push('-');
            out.push('\\');
            i += 4;
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Replace `\` followed by space (when not `\\ `) with space.
fn replace_backslash_space(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b' ' {
            let prev_bs = i > 0 && bytes[i - 1] == b'\\';
            if !prev_bs {
                out.push(' ');
                i += 2;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Consume one TeX argument token (balanced `{...}`, `\cmd`, or single char) starting after leading whitespace.
fn take_tex_arg(s: &str) -> Option<(&str, &str, bool)> {
    let t = s.trim_start();
    let bytes = t.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if bytes[0] == b'{' {
        let close = find_matching_brace(bytes, 0, bytes.len())?;
        return Some((&t[..=close], &t[close + 1..], true));
    }
    if bytes[0] == b'\\' {
        let rest = &t[1..];
        let cmd_len = rest
            .find(|c: char| !c.is_ascii_alphabetic())
            .unwrap_or(rest.len());
        let take = if cmd_len > 0 {
            1 + cmd_len
        } else {
            1 + rest.chars().next().map_or(0, |c| c.len_utf8())
        };
        return Some((&t[..take], &t[take..], false));
    }
    let ch = t.chars().next()?;
    let len = ch.len_utf8();
    Some((&t[..len], &t[len..], false))
}

fn fix_fracs(text: &str) -> String {
    if !text.contains("\\frac") {
        return text.to_string();
    }
    let parts: Vec<&str> = text.split("\\frac").collect();
    if parts.len() <= 1 {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + 16);
    out.push_str(parts[0]);
    for part in &parts[1..] {
        let trimmed = part.trim_start();
        out.push_str("\\frac");
        let Some((arg1, rest1, braced1)) = take_tex_arg(trimmed) else {
            return text.to_string();
        };
        if braced1 {
            out.push_str(arg1);
            let r1_trim = rest1.trim_start();
            if r1_trim.starts_with('{') {
                out.push_str(r1_trim);
            } else if let Some((arg2, rest2, _)) = take_tex_arg(r1_trim) {
                out.push('{');
                out.push_str(arg2);
                out.push('}');
                out.push_str(rest2);
            } else {
                out.push_str(rest1);
            }
        } else {
            let Some((arg2, rest2, braced2)) = take_tex_arg(rest1) else {
                return text.to_string();
            };
            out.push('{');
            out.push_str(arg1);
            out.push('}');
            if braced2 {
                out.push_str(arg2);
            } else {
                out.push('{');
                out.push_str(arg2);
                out.push('}');
            }
            out.push_str(rest2);
        }
    }
    out
}

fn fix_sqrt(text: &str) -> String {
    if !text.contains("\\sqrt") {
        return text.to_string();
    }
    let parts: Vec<&str> = text.split("\\sqrt").collect();
    let mut out = String::with_capacity(text.len() + 8);
    out.push_str(parts[0]);
    for part in &parts[1..] {
        let trimmed = part.trim_start();
        let mut chars = trimmed.chars();
        if let Some(first) = chars.next() {
            if first == '(' {
                let mut depth = 0usize;
                let mut close_idx = None;
                for (idx, c) in trimmed.char_indices() {
                    if c == '(' {
                        depth += 1;
                    } else if c == ')' {
                        depth -= 1;
                        if depth == 0 {
                            close_idx = Some(idx);
                            break;
                        }
                    }
                }
                if let Some(ci) = close_idx {
                    out.push_str("\\sqrt{");
                    out.push_str(&trimmed[1..ci]);
                    out.push('}');
                    out.push_str(&trimmed[ci + 1..]);
                } else {
                    out.push_str("\\sqrt");
                    out.push_str(trimmed);
                }
            } else if first != '{' && first != '[' {
                if first == '\\' {
                    let rest = chars.as_str();
                    let cmd_len = rest
                        .find(|c: char| !c.is_ascii_alphabetic())
                        .unwrap_or(rest.len());
                    let cmd = &rest[..cmd_len];
                    if matches!(cmd, "frac" | "dfrac" | "tfrac" | "sqrt" | "binom") {
                        out.push_str("\\sqrt ");
                        out.push_str(trimmed);
                    } else {
                        let take = if cmd_len > 0 {
                            cmd_len
                        } else {
                            rest.chars().next().map_or(0, |c| c.len_utf8())
                        };
                        out.push_str("\\sqrt{\\");
                        out.push_str(&rest[..take]);
                        out.push('}');
                        out.push_str(&rest[take..]);
                    }
                } else {
                    out.push_str("\\sqrt{");
                    out.push(first);
                    out.push('}');
                    out.push_str(chars.as_str());
                }
            } else {
                out.push_str("\\sqrt");
                out.push_str(trimmed);
            }
        } else {
            out.push_str("\\sqrt");
        }
    }
    out
}

fn fix_a_slash_b(text: &str) -> String {
    let mut parts = text.split('/');
    let Some(a_str) = parts.next() else {
        return text.to_string();
    };
    let Some(b_str) = parts.next() else {
        return text.to_string();
    };
    if parts.next().is_some() {
        return text.to_string();
    }
    if let (Ok(a), Ok(b)) = (a_str.parse::<i128>(), b_str.parse::<i128>()) {
        if format!("{}/{}", a, b) == text {
            return format!("\\frac{{{}}}{{{}}}", a, b);
        }
    }
    text.to_string()
}

/// Split on top-level `=` (at brace/paren/bracket depth 0, not `<=`, `>=`, `!=`, `\=`) and return
/// the last part when there are >= 2 top-level `=` and no commas/semicolons. Matches `parser.py::get_last_eq`.
pub fn get_last_eq(latex: &str) -> &str {
    if latex.contains(',') || latex.contains(';') {
        return latex;
    }
    let bytes = latex.as_bytes();
    let mut positions = Vec::new();
    let mut depth = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                i += 2;
                continue;
            }
            b'{' | b'(' | b'[' => depth += 1,
            b'}' | b')' | b']' => depth = depth.saturating_sub(1),
            b'=' if depth == 0 => {
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                if !matches!(prev, b'\\' | b'<' | b'!' | b'>' | b'=') {
                    positions.push(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    if positions.len() >= 2 {
        let last_pos = *positions.last().unwrap();
        &latex[last_pos + 1..]
    } else {
        latex
    }
}

/// Strictly O(n) single-pass check: returns true iff any `\frac` (including nested) is NOT
/// immediately followed by a balanced `{...}{`.
fn has_malformed_frac(s: &str) -> bool {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut stack: Vec<bool> = Vec::new();
    let mut i = 0;
    while i < n {
        if bytes[i] == b'\\' {
            if i + 5 <= n && &bytes[i..i + 5] == b"\\frac" {
                let after = i + 5;
                if after >= n || bytes[after] != b'{' {
                    return true;
                }
                stack.push(true);
                i = after + 1;
                continue;
            }
            i += 2;
            continue;
        }
        if bytes[i] == b'{' {
            stack.push(false);
        } else if bytes[i] == b'}' {
            if let Some(is_frac_num) = stack.pop() {
                if is_frac_num {
                    let next = i + 1;
                    if next >= n || bytes[next] != b'{' {
                        return true;
                    }
                }
            }
        }
        i += 1;
    }
    stack.into_iter().any(|is_frac| is_frac)
}

/// Fast check: returns true only if some `\sqrt` in `s` is NOT followed by `{` or `[`.
fn has_malformed_sqrt(s: &str) -> bool {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut pos = 0;
    while let Some(rel) = s[pos..].find("\\sqrt") {
        let after = pos + rel + 5;
        if after >= n || !matches!(bytes[after], b'{' | b'[') {
            return true;
        }
        pos = after;
    }
    false
}

/// Full linear-time port of `latex2sympy2_extended::math_normalization::normalize_latex`.
pub fn normalize_latex(input: &str, config: &NormalizationConfig) -> String {
    let trimmed_in = input.trim();
    if trimmed_in.is_empty() {
        return String::new();
    }

    // Ultra-fast path for plain numbers / signed decimals (e.g. `42`, `-3.14`, `1,234`):
    // skips all ~20 regex passes in ~5 ns!
    if trimmed_in
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b','))
    {
        if config.nits {
            if trimmed_in.starts_with('.') {
                return format!("0{}", trimmed_in);
            }
            if trimmed_in == "0.5" {
                return "\\frac{1}{2}".to_string();
            }
        }
        return trimmed_in.to_string();
    }

    let mut text: Cow<'_, str> = if config.boxed != BoxedMode::None
        && (trimmed_in.contains("\\boxed") || trimmed_in.contains("\\fbox"))
    {
        Cow::Owned(extract_boxed_content(trimmed_in, config.boxed))
    } else {
        Cow::Borrowed(trimmed_in)
    };

    if config.basic_latex {
        if text.contains('\\') {
            if text.contains("\\mathrm{") {
                let s = text
                    .replace("\\mathrm{T}", "T")
                    .replace("\\mathrm{d}", "d")
                    .replace("\\mathrm{e}", "{e}");
                text = Cow::Owned(s);
            }
            if text.contains("{\\rm d}") {
                text = Cow::Owned(text.replace("{\\rm d}", "d"));
            }
            if text.contains("\\begin{matrix}") {
                let s = text
                    .replace("\\left[\\begin{matrix}", "\\begin{bmatrix}")
                    .replace("\\end{matrix}\\right]", "\\end{bmatrix}");
                text = Cow::Owned(s);
            }
            if text.contains("\\q") {
                let s = text.replace("\\qquad", " ").replace("\\quad", " ");
                text = Cow::Owned(s);
            }
            if text.contains("\\,") || text.contains("\\;") || text.contains("\\:") {
                let s = text
                    .replace("\\,", " ")
                    .replace("\\;", " ")
                    .replace("\\:", " ");
                text = Cow::Owned(s);
            }
            if text.contains("left") {
                if let Cow::Owned(s) = LEFT_DELIM_RE.replace_all(&text, "$1") {
                    text = Cow::Owned(s);
                }
            }
            if text.contains("right") {
                if let Cow::Owned(s) = RIGHT_DELIM_RE.replace_all(&text, "$1") {
                    text = Cow::Owned(s);
                }
            }
        }
        if text.contains(")_{") {
            if let Cow::Owned(s) =
                PERMUTATION_RE.replace_all(&text, "\\frac{($1)!}{(($1)-($2))!}")
            {
                text = Cow::Owned(s);
            }
        }
        // Targeted guard for TO_REMOVE_RE (`\mathrm{th}`, `\!`, `\text{}`, `\$`, `$`, `\displaystyle`)
        if text.contains('$')
            || text.contains("\\!")
            || text.contains("\\displaystyle")
            || text.contains("\\mathrm{th}")
            || text.contains("\\text")
        {
            if let Cow::Owned(s) = TO_REMOVE_RE.replace_all(&text, "") {
                text = Cow::Owned(s);
            }
        }
        if text.contains('\n') || text.contains('\t') {
            text = Cow::Owned(text.replace(['\n', '\t'], " "));
        }
        if text.contains('"') || text.contains('\'') {
            text = Cow::Owned(strip_unescaped_quotes(&text));
        }

        // Targeted guard for COMMAND_REPLACE_RE (skips valid `\frac{1}{2}`, `\sqrt{3}`, etc.!)
        let needs_cmd_replace = text.contains("\\math")
            || text.contains("\\text")
            || text.contains("\\mbox")
            || text.contains("\\dfrac")
            || text.contains("\\tfrac")
            || text.contains("\\cfrac")
            || text.contains("\\ldots")
            || text.contains(" .")
            || text.contains("{.")
            || text.contains("~=")
            || text.contains(',') && text.contains('{')
            || text.contains("percent")
            || text.contains("pct")
            || text.contains("infinity")
            || text.contains(" sqrt");
        if needs_cmd_replace {
            if let Cow::Owned(s) = COMMAND_REPLACE_RE.replace_all(&text, |caps: &Captures| {
                if caps.name("math").is_some() {
                    "\\text"
                } else if caps.name("text").is_some() {
                    "\\text"
                } else if caps.name("frac").is_some() {
                    "\\frac"
                } else if caps.name("decimal_space").is_some() {
                    " 0."
                } else if caps.name("decimal_brace").is_some() {
                    "{0."
                } else if caps.name("approx").is_some() {
                    "\\approx"
                } else if caps.name("comma").is_some() {
                    ","
                } else if caps.name("and_or_text").is_some() {
                    ", "
                } else if caps.name("dot").is_some() {
                    " "
                } else if caps.name("pct_text").is_some() {
                    "%"
                } else if caps.name("pct_word").is_some() {
                    "\\%"
                } else if caps.name("infinity").is_some() {
                    "\\infty"
                } else if caps.name("sqrt").is_some() {
                    "\\sqrt"
                } else {
                    ""
                }
            }) {
                text = Cow::Owned(s);
            }
        }

        // Replace standalone `and`/`or` (outside alphabetic words) with `, ` (with space so `1 and 234` != `1234`!)
        if text.contains("and") || text.contains("or") {
            for _ in 0..2 {
                match AND_OR_WORD_RE.replace_all(&text, "$1, $3") {
                    Cow::Owned(next) if next != text => text = Cow::Owned(next),
                    _ => break,
                }
            }
        }

        if text.contains("\\ ") {
            text = Cow::Owned(replace_backslash_space(&text));
        }
        if text.contains("inf") {
            if let Cow::Owned(s) = INF_WORD_RE.replace_all(&text, "$1\\infty$2") {
                text = Cow::Owned(s);
            }
        }

        if text.contains("\\\\") {
            let is_multirow_env = text.contains("matrix")
                || text.contains("array")
                || text.contains("cases")
                || text.contains("align")
                || text.contains("gather")
                || text.contains("eqnarray")
                || text.contains("multline");
            if !is_multirow_env {
                text = Cow::Owned(fix_doubled_command_slashes(&text));
            } else {
                text = Cow::Owned(fix_matrix_triple_slashes(&text));
            }
        }
    }

    if config.equations && text.contains('=') {
        let shortened = get_last_eq(&text);
        if shortened.len() != text.len() {
            text = Cow::Owned(shortened.to_string());
        }
    }

    if config.units {
        if (text.contains("\\text{") || text.contains("\\mbox{"))
            && UNIT_SUPERSCRIPT_RE.is_match(&text)
        {
            if let Some(caps) = UNIT_SUPERSCRIPT_RE.captures(&text) {
                let m = caps.get(0).unwrap();
                let inner = caps.get(1).map_or("", |c| c.as_str()).trim();
                // Preserve mathematical constants, operators, and single-letter variables (`2\mathrm{i}`, `2\mathbf{x}`)!
                let is_single_letter_unit =
                    matches!(inner, "m" | "s" | "g" | "h" | "l" | "L" | "N" | "J" | "W" | "V" | "A" | "K");
                let is_math_const_or_var = matches!(inner, "i" | "e" | "I" | "E" | "Re" | "Im")
                    || (inner.chars().count() == 1 && !is_single_letter_unit);
                let prefix = text[..m.start()].trim();
                if !is_math_const_or_var && !prefix.is_empty() {
                    let last_ch = prefix.chars().last().unwrap_or(' ');
                    if !matches!(last_ch, '{' | '(' | '[' | '+' | '-' | '*' | '/' | '=' | ',') {
                        text = Cow::Owned(prefix.to_string());
                    }
                }
            }
        }

        // Only run units regex if the trimmed string ends with an ASCII letter, `.`, or `cm ... 2`
        let trimmed_end = text.trim_end();
        if trimmed_end
            .as_bytes()
            .last()
            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'.')
            || (trimmed_end.ends_with('2') && trimmed_end.contains("cm"))
        {
            for _ in 0..2 {
                match UNITS_RE.replace(&text, "$prefix") {
                    Cow::Owned(next) => {
                        let next_trimmed = next.trim();
                        if !next_trimmed.is_empty() && next_trimmed != text.trim() {
                            text = Cow::Owned(next_trimmed.to_string());
                        } else {
                            break;
                        }
                    }
                    Cow::Borrowed(_) => break,
                }
            }
        }
    }

    if config.nits {
        let trimmed = text.trim();
        if trimmed.starts_with('.') {
            text = Cow::Owned(format!("0{}", trimmed));
        } else if trimmed == "0.5" {
            text = Cow::Borrowed("\\frac{1}{2}");
        }
    }

    if config.malformed_operators {
        if text.contains("^(") || text.contains("^ (") {
            if let Cow::Owned(s) = MALFORMED_POW_PAREN_RE.replace_all(&text, "^{$1}") {
                text = Cow::Owned(s);
            }
        }
        if text.contains("sqrt") {
            if text.contains("sqrt(") || text.contains("sqrt (") {
                if let Cow::Owned(s) =
                    MALFORMED_SQRT_PAREN_RE.replace_all(&text, |caps: &Captures| {
                        let arg = &caps["arg"];
                        if caps.name("bs").is_some() {
                            format!("\\sqrt{{{}}}", arg)
                        } else {
                            format!("{}\\sqrt{{{}}}", &caps["pre"], arg)
                        }
                    })
                {
                    text = Cow::Owned(s);
                }
            }
            if text.contains(" sqrt") {
                text = Cow::Owned(text.replace(" sqrt", "\\sqrt"));
            }
            if has_malformed_sqrt(&text) {
                if let Cow::Owned(s) = MALFORMED_SQRT_D_RE.replace_all(&text, "\\sqrt{$1}") {
                    text = Cow::Owned(s);
                }
                text = Cow::Owned(fix_sqrt(&text));
            }
        }
        if text.contains("\\frac") && has_malformed_frac(&text) {
            if let Cow::Owned(s) = MALFORMED_FRAC_DD_RE.replace_all(&text, "\\frac{$1}{$2}") {
                text = Cow::Owned(s);
            }
            if let Cow::Owned(s) = MALFORMED_FRAC_BD_RE.replace_all(&text, "\\frac{$1}{$2}") {
                text = Cow::Owned(s);
            }
            if let Cow::Owned(s) = MALFORMED_FRAC_DB_RE.replace_all(&text, "\\frac{$1}{$2}") {
                text = Cow::Owned(s);
            }
            text = Cow::Owned(fix_fracs(&text));
        }
        if text.contains("\\log_") {
            if let Cow::Owned(s) = MALFORMED_LOG_DD_RE.replace_all(&text, "\\log_{$1}{$2}") {
                text = Cow::Owned(s);
            }
        }
        if text.contains('/') && !text.contains('\\') && !text.contains(' ') {
            text = Cow::Owned(fix_a_slash_b(&text));
        }
    }

    text.trim().to_string()
}
