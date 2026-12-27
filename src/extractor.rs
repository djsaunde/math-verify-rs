//! Linear-time answer extractor replacing `math_verify/parser.py`'s massive backtracking regexes.
//!
//! Performs single-pass scanning for LaTeX environments and `\boxed{...}` spans,
//! combined with guaranteed O(n) DFA regexes for anchors, expressions, numbers, and strings.

use crate::ast::{Expr, ParsedItem};
use crate::config::{
    BoxedMode, BudgetConfig, ExprExtractionConfig, ExtractionMode, ExtractionTarget, FallbackMode,
    LatexExtractionConfig, StringExtractionConfig,
};
use crate::normalizer::{find_matching_brace, get_last_eq, normalize_latex};
use crate::parser::{parse_latex_expr, parse_plain_expr};
use crate::simplify::simplify_basic;
use num_bigint::BigInt;
use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::BTreeMap;

static PERCENT_SUFFIX_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^\s*(?:\\?%|[Pp]ercent|[Pp]ercentage|[Pp]ct)\b|^\s*\\?%").unwrap());

static CONNECTOR_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^\s*(?:,?\s*and\b|,?\s*or\b|,)").unwrap());

static PLAIN_FRAC_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"-?\\frac\{-?\d+(?:[.,]\d+)?\}\{-?\d+(?:[.,]\d+)?\}").unwrap());

static FINAL_ANSWER_IHOPE_PREFIX_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)final answer is:?\s*$").unwrap());

static IHOPE_SUFFIX_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^\.?\s?I hope").unwrap());

static FINAL_ANSWER_IS_PREFIX_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?is)final answer.{0,100}?\s+is:?\s*$").unwrap());

static ANSWER_COLON_PREFIX_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?is)answer:.{0,50}?$").unwrap());

static ANSWER_PREFIX_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)answer.{0,50}?$").unwrap());

// Plain expression & number regexes (guaranteed O(n) DFA)
static EXPR_OR_NUM_RE: Lazy<Regex> = Lazy::new(|| {
    let currency = r"[\$€£¥₹₽₪₩₫฿₡₢₣₤₥₦₧₨₭₮₯₰₱₲₳₴₵₶₷₸₺₻₼₾₿]";
    let number = concat!(
        r"(?:",
        r"(?P<integer1>-?[1-9]\d{0,2}(?:[ ,]\d{3})+)(?P<decimal1>\.\d+)?|",
        r"(?P<integer2>-?\d+)(?P<decimal2>[.,]\d+)|",
        r"(?P<decimal3>\.\d+)|",
        r"(?P<integer3>-?\d+)",
        r")(?P<percent>\s*(?:%|[Pp]ercent|[Pp]ercentage|[Pp]ct))?"
    );
    let expr = r"(?P<expr>-?\(?-?\d[\d\.\s\+\-\*×/\^\(\)÷]*[\+\-\*×/\^\(\)÷][\d\.\s\+\-\*×/\^\(\)÷]+\)?)";
    let prefix = r"(?:^|[\s=])(?:\*\*)?";
    let suffix = r"(?:\*\*)?(?:[.,:\s\)\$]|$)";
    let pat = format!(
        r"(?:(?P<expr_full>{prefix}{expr}{suffix})|(?P<num_full>{prefix}{currency}?{number}))"
    );
    Regex::new(&pat).unwrap()
});

#[derive(Debug, Clone)]
struct RawLatexAtom {
    start: usize,
    end: usize,
    content: String,
    is_boxed_raw: bool,
    contains_boxed: bool,
    is_percent: bool,
}

#[derive(Debug, Clone)]
struct CandidateMatch {
    start: usize,
    end: usize,
    priority: i32,
    kind: CandidateKind,
}

#[derive(Debug, Clone)]
enum CandidateKind {
    Latex {
        atoms: Vec<RawLatexAtom>,
        config: LatexExtractionConfig,
    },
    Expr {
        integer: Option<String>,
        decimal: Option<String>,
        expr_str: Option<String>,
        is_percent: bool,
    },
    String {
        extracted: String,
        lowercase: bool,
    },
}

/// Check if byte at `idx` is escaped by an odd number of preceding backslashes.
fn is_escaped(bytes: &[u8], idx: usize) -> bool {
    let mut count = 0usize;
    let mut i = idx;
    while i > 0 && bytes[i - 1] == b'\\' {
        count += 1;
        i -= 1;
    }
    count % 2 == 1
}

/// Scan `pred` in a single O(n) pass to collect all LaTeX environment spans.
fn scan_latex_atoms(pred: &str, include_plain_frac: bool) -> Vec<RawLatexAtom> {
    let bytes = pred.as_bytes();
    let n = bytes.len();
    let mut atoms = Vec::new();
    let mut i = 0;

    while i < n {
        // 1. Display dollar: $$...$$
        if bytes[i] == b'$' && i + 1 < n && bytes[i + 1] == b'$' && !is_escaped(bytes, i) {
            let content_start = i + 2;
            let mut j = content_start;
            let mut found = None;
            while j + 1 < n {
                if bytes[j] == b'$' && bytes[j + 1] == b'$' && !is_escaped(bytes, j) {
                    found = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end_content) = found {
                if end_content > content_start {
                    let content = &pred[content_start..end_content];
                    let raw_end = end_content + 2;
                    let (end, is_percent) = consume_percent_suffix(pred, raw_end);
                    atoms.push(RawLatexAtom {
                        start: i,
                        end,
                        content: content.to_string(),
                        is_boxed_raw: false,
                        contains_boxed: content.contains("\\boxed{") || content.contains("\\fbox{"),
                        is_percent,
                    });
                    i = end;
                    continue;
                }
            }
            i += 2;
            continue;
        }

        // 2. Display bracket: \[...\]
        if bytes[i] == b'\\' && i + 1 < n && bytes[i + 1] == b'[' && !is_escaped(bytes, i) {
            let content_start = i + 2;
            let mut j = content_start;
            let mut found = None;
            while j + 1 < n {
                if bytes[j] == b'\\' && bytes[j + 1] == b']' && !is_escaped(bytes, j) {
                    found = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end_content) = found {
                if end_content > content_start {
                    let content = &pred[content_start..end_content];
                    let raw_end = end_content + 2;
                    let (end, is_percent) = consume_percent_suffix(pred, raw_end);
                    atoms.push(RawLatexAtom {
                        start: i,
                        end,
                        content: content.to_string(),
                        is_boxed_raw: false,
                        contains_boxed: content.contains("\\boxed{") || content.contains("\\fbox{"),
                        is_percent,
                    });
                    i = end;
                    continue;
                }
            }
            i += 2;
            continue;
        }

        // 3. Inline parenthesis: \(...\) (single-line only, matching parser.py)
        if bytes[i] == b'\\' && i + 1 < n && bytes[i + 1] == b'(' && !is_escaped(bytes, i) {
            let content_start = i + 2;
            let mut j = content_start;
            let mut found = None;
            while j + 1 < n {
                if bytes[j] == b'\n' {
                    break;
                }
                if bytes[j] == b'\\' && bytes[j + 1] == b')' && !is_escaped(bytes, j) {
                    found = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end_content) = found {
                if end_content > content_start {
                    let content = &pred[content_start..end_content];
                    let raw_end = end_content + 2;
                    let (end, is_percent) = consume_percent_suffix(pred, raw_end);
                    atoms.push(RawLatexAtom {
                        start: i,
                        end,
                        content: content.to_string(),
                        is_boxed_raw: false,
                        contains_boxed: content.contains("\\boxed{") || content.contains("\\fbox{"),
                        is_percent,
                    });
                    i = end;
                    continue;
                }
            }
            i += 2;
            continue;
        }

        // 4. Inline dollar: $...$ (single-line only, not preceded by digit or \)
        if bytes[i] == b'$'
            && !is_escaped(bytes, i)
            && !(i > 0 && bytes[i - 1].is_ascii_digit())
            && !(i + 1 < n && bytes[i + 1] == b'$')
        {
            let content_start = i + 1;
            let mut j = content_start;
            let mut found = None;
            while j < n {
                if bytes[j] == b'\n' && !pred[content_start..j].contains("\\begin{") {
                    break;
                }
                if bytes[j] == b'\\' && j + 1 < n && bytes[j + 1] == b'$' {
                    j += 2;
                    continue;
                }
                if bytes[j] == b'$' && !is_escaped(bytes, j) {
                    found = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end_content) = found {
                if end_content > content_start {
                    let content = &pred[content_start..end_content];
                    let raw_end = end_content + 1;
                    let (end, is_percent) = consume_percent_suffix(pred, raw_end);
                    atoms.push(RawLatexAtom {
                        start: i,
                        end,
                        content: content.to_string(),
                        is_boxed_raw: false,
                        contains_boxed: content.contains("\\boxed{") || content.contains("\\fbox{"),
                        is_percent,
                    });
                    i = end;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        // 5. Inline bracket: \s[...]\s (single line, no nested brackets)
        if bytes[i].is_ascii_whitespace() && i + 1 < n && bytes[i + 1] == b'[' {
            let content_start = i + 2;
            let mut j = content_start;
            let mut found = None;
            while j < n {
                if matches!(bytes[j], b'\n' | b'[') {
                    break;
                }
                if bytes[j] == b']' && j + 1 < n && bytes[j + 1].is_ascii_whitespace() {
                    found = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end_content) = found {
                if end_content > content_start {
                    let content = &pred[content_start..end_content];
                    let raw_end = end_content + 2;
                    let (end, is_percent) = consume_percent_suffix(pred, raw_end);
                    atoms.push(RawLatexAtom {
                        start: i,
                        end,
                        content: content.to_string(),
                        is_boxed_raw: false,
                        contains_boxed: content.contains("\\boxed{") || content.contains("\\fbox{"),
                        is_percent,
                    });
                    i = end;
                    continue;
                }
            }
        }

        i += 1;
    }

    // 6. Standalone `\frac{num}{num}` outside already-matched math spans
    if include_plain_frac {
        for m in PLAIN_FRAC_RE.find_iter(pred) {
            let overlaps = atoms.iter().any(|a| m.start() >= a.start && m.end() <= a.end);
            if !overlaps {
                let (end, is_percent) = consume_percent_suffix(pred, m.end());
                atoms.push(RawLatexAtom {
                    start: m.start(),
                    end,
                    content: m.as_str().to_string(),
                    is_boxed_raw: false,
                    contains_boxed: false,
                    is_percent,
                });
            }
        }
        atoms.sort_by_key(|a| a.start);
    }

    atoms
}

/// Scan for raw `\boxed{...}` / `\fbox{...}` occurrences with balanced braces (even outside `$...$`).
fn scan_raw_boxed(pred: &str) -> Option<RawLatexAtom> {
    let bytes = pred.as_bytes();
    let n = bytes.len();
    let mut first_start: Option<usize> = None;
    let mut last_balanced_end: Option<usize> = None;
    let mut pos = 0;

    while pos < n {
        let b = pred[pos..].find("\\boxed{").map(|r| (pos + r, 6usize));
        let f = pred[pos..].find("\\fbox{").map(|r| (pos + r, 5usize));
        let (start, cmd_len) = match (b, f) {
            (Some(x), Some(y)) => if x.0 <= y.0 { x } else { y },
            (Some(x), None) => x,
            (None, Some(y)) => y,
            (None, None) => break,
        };
        let brace_pos = start + cmd_len;
        if let Some(close_pos) = find_matching_brace(bytes, brace_pos, n) {
            if first_start.is_none() {
                first_start = Some(start);
            }
            last_balanced_end = Some(close_pos + 1);
            pos = close_pos + 1;
        } else {
            pos = brace_pos + 1;
        }
    }

    let (start, end) = (first_start?, last_balanced_end?);
    let content = pred[start..end].to_string();
    let (final_end, is_percent) = consume_percent_suffix(pred, end);
    Some(RawLatexAtom {
        start,
        end: final_end,
        content,
        is_boxed_raw: true,
        contains_boxed: true,
        is_percent,
    })
}

fn consume_percent_suffix(pred: &str, pos: usize) -> (usize, bool) {
    if pos >= pred.len() {
        return (pos, false);
    }
    if let Some(m) = PERCENT_SUFFIX_RE.find(&pred[pos..]) {
        (pos + m.end(), true)
    } else {
        (pos, false)
    }
}

/// Group consecutive LaTeX atoms separated by `,`, `and`, `or` (up to 6 atoms, matching parser.py).
fn group_connected_atoms(pred: &str, atoms: &[RawLatexAtom], only_boxed: bool) -> Vec<(usize, usize, Vec<RawLatexAtom>)> {
    let filtered: Vec<&RawLatexAtom> = if only_boxed {
        atoms.iter().filter(|a| a.contains_boxed).collect()
    } else {
        atoms.iter().collect()
    };

    let mut groups = Vec::new();
    let mut i = 0;
    while i < filtered.len() {
        let mut chain = vec![filtered[i].clone()];
        let start = filtered[i].start;
        let mut end = filtered[i].end;
        let mut j = i + 1;
        while j < filtered.len() && chain.len() < 6 {
            let between = &pred[end..filtered[j].start];
            if let Some(m) = CONNECTOR_RE.find(between) {
                if m.end() == between.trim_end().len() {
                    chain.push(filtered[j].clone());
                    end = filtered[j].end;
                    j += 1;
                    continue;
                }
            }
            break;
        }
        groups.push((start, end, chain));
        i = j;
    }
    groups
}

/// Determine anchor priorities for a candidate span `[start, end]` in `pred`.
/// Respects non-greedy anchor semantics: an anchor only binds to the FIRST span after it
/// (so `Answer: $98$. There are $4\cdot 97$` binds `Answer:` to `$98$`, NOT to `$4\cdot 97$`).
fn anchor_priorities_for_span(
    pred: &str,
    start: usize,
    end: usize,
    prev_span_end: Option<usize>,
) -> Vec<(i32, usize, usize)> {
    let mut out = Vec::new();
    // Look back at most 160 bytes, and never reach past the previous span's start/end for non-greedy anchors!
    let min_boundary = prev_span_end.unwrap_or(0);
    let lookback_start = floor_char_boundary(pred, start.saturating_sub(160).max(min_boundary));
    let prefix = &pred[lookback_start..start];
    let suffix = &pred[end..];

    // Priority 0: "final answer is:? <span?>.? I hope"
    if let Some(pm) = FINAL_ANSWER_IHOPE_PREFIX_RE.find(prefix) {
        if let Some(sm) = IHOPE_SUFFIX_RE.find(suffix) {
            out.push((0, lookback_start + pm.start(), end + sm.end()));
        }
    }
    // Priority 50: "final answer.{0,100}? is:? <span?>"
    if let Some(pm) = FINAL_ANSWER_IS_PREFIX_RE.find(prefix) {
        out.push((50, lookback_start + pm.start(), end));
    }
    // Priority 100: "answer:.{0,50}? <span?>"
    if let Some(pm) = ANSWER_COLON_PREFIX_RE.find(prefix) {
        out.push((100, lookback_start + pm.start(), end));
    }
    // Priority 200: "answer.{0,50}? <span?>"
    if let Some(pm) = ANSWER_PREFIX_RE.find(prefix) {
        out.push((200, lookback_start + pm.start(), end));
    }
    out
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn collect_latex_candidates(pred: &str, cfg: &LatexExtractionConfig, out: &mut Vec<CandidateMatch>) {
    let atoms = scan_latex_atoms(pred, true);
    let groups = group_connected_atoms(pred, &atoms, false);

    let mut prev_end: Option<usize> = None;
    for (start, end, chain) in groups {
        for (prio, astart, aend) in anchor_priorities_for_span(pred, start, end, prev_end) {
            out.push(CandidateMatch {
                start: astart,
                end: aend,
                priority: prio,
                kind: CandidateKind::Latex {
                    atoms: chain.clone(),
                    config: cfg.clone(),
                },
            });
        }
        if cfg.try_extract_without_anchor {
            out.push(CandidateMatch {
                start,
                end,
                priority: 300,
                kind: CandidateKind::Latex {
                    atoms: chain,
                    config: cfg.clone(),
                },
            });
        }
        prev_end = Some(end);
    }

    if cfg.boxed_match_priority >= 0 {
        let boxed_groups = group_connected_atoms(pred, &atoms, true);
        for (start, end, chain) in boxed_groups {
            out.push(CandidateMatch {
                start,
                end,
                priority: cfg.boxed_match_priority,
                kind: CandidateKind::Latex {
                    atoms: chain,
                    config: cfg.clone(),
                },
            });
        }
        if let Some(raw_boxed) = scan_raw_boxed(pred) {
            let start = raw_boxed.start;
            let end = raw_boxed.end;
            out.push(CandidateMatch {
                start,
                end,
                priority: cfg.boxed_match_priority,
                kind: CandidateKind::Latex {
                    atoms: vec![raw_boxed],
                    config: cfg.clone(),
                },
            });
        }
    }
}

fn collect_expr_candidates(pred: &str, cfg: &ExprExtractionConfig, out: &mut Vec<CandidateMatch>) {
    // Scan plain numbers & expressions
    let mut prev_end: Option<usize> = None;
    for caps in EXPR_OR_NUM_RE.captures_iter(pred) {
        let m = caps.get(0).unwrap();
        let start = m.start();
        let end = m.end();

        // Reject `XDY2K` or digits preceded by digit (mimics `(?<!\d)`)
        let expr_str = caps.name("expr").map(|x| x.as_str().to_string());
        let integer = caps
            .name("integer1")
            .or_else(|| caps.name("integer2"))
            .or_else(|| caps.name("integer3"))
            .map(|x| x.as_str().to_string());
        let decimal = caps
            .name("decimal1")
            .or_else(|| caps.name("decimal2"))
            .or_else(|| caps.name("decimal3"))
            .map(|x| x.as_str().to_string());
        let is_percent = caps.name("percent").is_some();

        // Check `not followed by \s*=` for answer-anchored matches
        let followed_by_eq = pred[end..].trim_start().starts_with('=');

        let kind = CandidateKind::Expr {
            integer,
            decimal,
            expr_str,
            is_percent,
        };

        for (prio, astart, aend) in anchor_priorities_for_span(pred, start, end, prev_end) {
            if (prio == 100 || prio == 200) && followed_by_eq {
                continue;
            }
            out.push(CandidateMatch {
                start: astart,
                end: aend,
                priority: prio,
                kind: kind.clone(),
            });
        }
        if cfg.try_extract_without_anchor {
            out.push(CandidateMatch {
                start,
                end,
                priority: 300,
                kind,
            });
        }
        prev_end = Some(end);
    }
}

fn collect_string_candidates(
    pred: &str,
    cfg: &StringExtractionConfig,
    out: &mut Vec<CandidateMatch>,
) {
    if cfg.strings.is_empty() {
        return;
    }
    let escaped: Vec<String> = cfg.strings.iter().map(|s| regex::escape(s)).collect();
    let keys = format!("(?P<key>{})", escaped.join("|"));

    let ans_prefix = r"(?:^|\s)(?:\*\*)?";
    let ans_suffix = r"(?:\*\*)?(?:\.|,|:|\s|$)";
    let ans_re = format!("{}{}{}", ans_prefix, keys, ans_suffix);
    let ans_start_re = format!(r"^(?:\*\*)?{}{}", keys, ans_suffix);

    let patterns: Vec<(String, i32)> = {
        let mut v = vec![
            (format!(r"(?i:final answer is):?\s*{}\.?\s?I hope", keys), 0),
            (format!(r"(?is:final answer.{{0,100}}?)\s+is:?\s*{}", keys), 50),
            (format!(r"(?is:answer):.{{0,50}}?{}", ans_re), 100),
            (format!(r"(?is:answer).{{0,50}}?{}", ans_re), 200),
        ];
        if cfg.try_extract_without_anchor {
            v.push((ans_start_re, 250));
            v.push((ans_re, 300));
        }
        v
    };

    for (pat, prio) in patterns {
        if let Ok(re) = Regex::new(&pat) {
            for caps in re.captures_iter(pred) {
                let m = caps.get(0).unwrap();
                if let Some(k) = caps.name("key") {
                    out.push(CandidateMatch {
                        start: m.start(),
                        end: m.end(),
                        priority: prio,
                        kind: CandidateKind::String {
                            extracted: k.as_str().to_string(),
                            lowercase: cfg.lowercase,
                        },
                    });
                }
            }
        }
    }
}

fn parse_latex_with_last_eq_fallback(latex: &str, budget: &BudgetConfig) -> Option<Expr> {
    if let Ok(expr) = parse_latex_expr(latex, budget) {
        return Some(expr);
    }
    let last_eq = get_last_eq(latex);
    if last_eq != latex {
        if let Ok(expr) = parse_latex_expr(last_eq, budget) {
            return Some(expr);
        }
    }
    None
}

fn evaluate_candidate(
    cand: &CandidateMatch,
    budget: &BudgetConfig,
) -> (Option<ParsedItem>, String) {
    match &cand.kind {
        CandidateKind::Latex { atoms, config } => {
            let mut exprs: Vec<Option<Expr>> = Vec::with_capacity(atoms.len());
            let mut strs: Vec<String> = Vec::with_capacity(atoms.len());

            for atom in atoms {
                let mut norm_cfg = config.normalization_config.clone();
                if atom.is_boxed_raw {
                    norm_cfg.boxed = BoxedMode::Last;
                }
                let normalized = normalize_latex(&atom.content, &norm_cfg);
                strs.push(normalized.clone());

                if normalized.is_empty() {
                    exprs.push(None);
                    continue;
                }

                let parsed = parse_latex_with_last_eq_fallback(&normalized, budget).map(|e| {
                    let e = simplify_basic(e, budget);
                    if atom.is_percent {
                        Expr::Percent(Box::new(e))
                    } else {
                        e
                    }
                });
                exprs.push(parsed);
            }

            if exprs.is_empty() {
                return (None, String::new());
            }

            if exprs.len() > 1 && exprs.iter().all(|e| e.is_some()) {
                let mut elems = Vec::new();
                for e in exprs.into_iter().flatten() {
                    if let Expr::FiniteSet(inner) = e {
                        elems.extend(inner);
                    } else {
                        elems.push(e);
                    }
                }
                return (
                    Some(ParsedItem::Expr(Expr::FiniteSet(elems))),
                    strs.join(" and "),
                );
            }

            let first_expr = exprs.into_iter().next().flatten().map(ParsedItem::Expr);
            let first_str = strs.into_iter().next().unwrap_or_default();
            (first_expr, first_str)
        }

        CandidateKind::Expr {
            integer,
            decimal,
            expr_str,
            is_percent,
            ..
        } => {
            if integer.is_some() || decimal.is_some() {
                let mut int_part = integer
                    .as_deref()
                    .unwrap_or("")
                    .replace([',', ' '], "");
                let neg = int_part.starts_with('-');
                let digits = if neg { &int_part[1..] } else { &int_part[..] };
                let stripped = digits.trim_start_matches('0');
                int_part = if stripped.is_empty() {
                    if neg && decimal.is_some() {
                        "-0".to_string()
                    } else {
                        "0".to_string()
                    }
                } else if neg {
                    format!("-{}", stripped)
                } else {
                    stripped.to_string()
                };

                let dec_part = decimal
                    .as_deref()
                    .unwrap_or("")
                    .replace(',', ".");
                let number_str = format!("{}{}", int_part, dec_part);

                let num_expr = if dec_part.is_empty() {
                    int_part
                        .parse::<BigInt>()
                        .ok()
                        .map(Expr::Int)
                } else {
                    number_str
                        .parse::<f64>()
                        .ok()
                        .map(|f| Expr::Float(f, number_str.clone()))
                };

                let wrapped = num_expr.map(|e| {
                    let e = if *is_percent {
                        Expr::Percent(Box::new(e))
                    } else {
                        e
                    };
                    ParsedItem::Expr(e)
                });
                return (wrapped, number_str);
            }

            if let Some(es) = expr_str {
                let cleaned = es.replace('\n', " ").replace('^', "**").replace('×', "*").replace('÷', "/");
                let parsed = parse_plain_expr(&cleaned, budget)
                    .ok()
                    .map(|e| ParsedItem::Expr(simplify_basic(e, budget)));
                return (parsed, es.clone());
            }

            (None, String::new())
        }

        CandidateKind::String {
            extracted,
            lowercase,
        } => {
            let parsed = if *lowercase {
                extracted.to_lowercase()
            } else {
                extracted.clone()
            };
            (Some(ParsedItem::Str(parsed)), extracted.clone())
        }
    }
}

/// Fast case-insensitive ASCII substring check.
fn contains_ascii_ci(haystack: &str, needle_lower: &[u8]) -> bool {
    let hb = haystack.as_bytes();
    let nl = needle_lower.len();
    if nl == 0 || hb.len() < nl {
        return false;
    }
    hb.windows(nl)
        .any(|w| w.iter().zip(needle_lower).all(|(a, b)| a.to_ascii_lowercase() == *b))
}

/// Top-level extraction + parsing entry point mirroring `math_verify.parse(...)`.
/// Uses priority-aware lazy scanning: when a high-priority LaTeX/boxed candidate succeeds
/// and no competing higher-or-equal-priority anchor exists in `pred`, expensive full-text
/// regex scans (like plain-expression extraction across 10KB CoTs) are skipped completely.
pub fn extract_and_parse(
    pred: &str,
    targets: &[ExtractionTarget],
    fallback_mode: FallbackMode,
    extraction_mode: ExtractionMode,
    budget: &BudgetConfig,
) -> Vec<ParsedItem> {
    // Fast path: if a LatexExtractionConfig has boxed_match_priority == 0, there is no
    // "final answer" anchor in `pred`, and no StringExtractionConfig, we can resolve
    // boxed matches directly without running `EXPR_OR_NUM_RE` across a long CoT!
    let has_string_target = targets
        .iter()
        .any(|t| matches!(t, ExtractionTarget::String(_)));
    let has_final_answer = contains_ascii_ci(pred, b"final answer");
    let has_boxed_token = pred.contains("\\boxed{") || pred.contains("\\fbox{");

    if !has_string_target && has_boxed_token && !has_final_answer {
        let mut prio0_latex: Vec<CandidateMatch> = Vec::new();
        for target in targets {
            if let ExtractionTarget::Latex(cfg) = target {
                if cfg.boxed_match_priority == 0 {
                    let atoms = scan_latex_atoms(pred, false);
                    for (start, end, chain) in group_connected_atoms(pred, &atoms, true) {
                        prio0_latex.push(CandidateMatch {
                            start,
                            end,
                            priority: 0,
                            kind: CandidateKind::Latex {
                                atoms: chain,
                                config: cfg.clone(),
                            },
                        });
                    }
                    if let Some(raw_boxed) = scan_raw_boxed(pred) {
                        prio0_latex.push(CandidateMatch {
                            start: raw_boxed.start,
                            end: raw_boxed.end,
                            priority: 0,
                            kind: CandidateKind::Latex {
                                atoms: vec![raw_boxed],
                                config: cfg.clone(),
                            },
                        });
                    }
                }
            }
        }
        if !prio0_latex.is_empty() {
            prio0_latex.sort_by(|a, b| b.end.cmp(&a.end).then_with(|| a.start.cmp(&b.start)));
            let mut extracted = Vec::new();
            let mut first_fb: Option<String> = None;
            for cand in &prio0_latex {
                let (parsed, fb) = evaluate_candidate(cand, budget);
                if first_fb.is_none() && !fb.is_empty() {
                    first_fb = Some(fb);
                }
                if let Some(item) = parsed {
                    extracted.push(item);
                    break;
                }
                if extraction_mode == ExtractionMode::FirstMatch {
                    break;
                }
            }
            if !extracted.is_empty() {
                if fallback_mode == FallbackMode::FirstMatch {
                    if let Some(fb) = first_fb {
                        extracted.push(ParsedItem::Str(fb));
                    }
                }
                return extracted;
            }
        }
    }

    let mut candidates: Vec<CandidateMatch> = Vec::new();
    let has_answer_word = has_final_answer || contains_ascii_ci(pred, b"answer");

    // Collect LaTeX and String targets first; only scan Expr targets lazily if needed
    let mut expr_targets: Vec<&ExprExtractionConfig> = Vec::new();
    for target in targets {
        match target {
            ExtractionTarget::Latex(cfg) => collect_latex_candidates(pred, cfg, &mut candidates),
            ExtractionTarget::Expr(cfg) => expr_targets.push(cfg),
            ExtractionTarget::String(cfg) => collect_string_candidates(pred, cfg, &mut candidates),
        }
    }

    // If we have Expr targets, check whether any existing candidate can be beaten/tied by Expr
    // (Expr has anchors at 0/50 if `final answer`, 100/200 if `answer`, and unanchored at 300).
    let best_expr_possible_prio = if expr_targets.is_empty() {
        i32::MAX
    } else if has_final_answer {
        0
    } else if has_answer_word {
        100
    } else if expr_targets.iter().any(|c| c.try_extract_without_anchor) {
        300
    } else {
        i32::MAX
    };

    let mut expr_collected = false;
    let mut by_priority: BTreeMap<i32, Vec<CandidateMatch>> = BTreeMap::new();
    for c in candidates {
        by_priority.entry(c.priority).or_default().push(c);
    }

    let mut extracted_predictions: Vec<ParsedItem> = Vec::new();
    let mut fallbacks: Vec<String> = Vec::new();
    let mut match_found = false;

    // Collect all distinct priorities we might need to visit, injecting Expr candidates only once
    // we reach `best_expr_possible_prio`!
    let mut visited_prio = i32::MIN;
    loop {
        let next_existing_prio = by_priority
            .range((std::ops::Bound::Excluded(visited_prio), std::ops::Bound::Unbounded))
            .next()
            .map(|(&p, _)| p);

        let should_collect_expr = !expr_collected
            && !expr_targets.is_empty()
            && match next_existing_prio {
                Some(p) => best_expr_possible_prio <= p,
                None => best_expr_possible_prio < i32::MAX,
            };

        if should_collect_expr {
            expr_collected = true;
            let mut expr_cands = Vec::new();
            for cfg in &expr_targets {
                collect_expr_candidates(pred, cfg, &mut expr_cands);
            }
            for c in expr_cands {
                by_priority.entry(c.priority).or_default().push(c);
            }
            continue;
        }

        let Some(prio) = next_existing_prio else {
            break;
        };
        visited_prio = prio;

        let mut group = by_priority.remove(&prio).unwrap();
        // Rightmost end position first; ties broken by leftmost start position (longest span)
        group.sort_by(|a, b| b.end.cmp(&a.end).then_with(|| a.start.cmp(&b.start)));

        for cand in &group {
            let (parsed, str_fallback) = evaluate_candidate(cand, budget);
            match_found = true;
            if !str_fallback.is_empty() {
                fallbacks.push(str_fallback);
            }
            if let Some(item) = parsed {
                extracted_predictions.push(item);
                break;
            }
            if extraction_mode == ExtractionMode::FirstMatch {
                break;
            }
        }

        if !extracted_predictions.is_empty()
            || (match_found && extraction_mode == ExtractionMode::FirstMatch)
        {
            break;
        }
    }

    if fallback_mode == FallbackMode::FirstMatch {
        if let Some(fb) = fallbacks.into_iter().next() {
            extracted_predictions.push(ParsedItem::Str(fb));
        }
    }

    extracted_predictions
}
