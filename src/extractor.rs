//! Linear-time, zero-copy answer extractor replacing `math_verify/parser.py`'s massive backtracking regexes.
//!
//! Performs single-pass borrowed scanning for LaTeX environments and `\boxed{...}` spans,
//! combined with guaranteed O(n) DFA regexes and fast paths for boxed, single-`$...$`,
//! and terminal GSM8K `####` answers.

use crate::ast::{Expr, ParsedItem};
use crate::config::{
    BoxedMode, BudgetConfig, ExprExtractionConfig, ExtractionMode, ExtractionTarget, FallbackMode,
    LatexExtractionConfig, StringExtractionConfig,
};
use crate::normalizer::{get_last_eq, normalize_latex};
use crate::parser::{parse_latex_expr, parse_plain_expr};
use crate::simplify::simplify_basic;
use memchr::{memchr, memchr2, memchr3, memmem};
use num_bigint::BigInt;
use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

static STRING_REGEX_CACHE: Lazy<Mutex<HashMap<(Vec<String>, bool), Vec<(Regex, i32)>>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

static PERCENT_SUFFIX_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^\s*(?:\\?%|[Pp]ercent|[Pp]ercentage|[Pp]ct)\b|^\s*\\?%").unwrap());

static CONNECTOR_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^\s*(?:,?\s*and\b|,?\s*or\b|,)").unwrap());

static PLAIN_FRAC_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"-?\\frac\{-?\d+(?:[.,]\d+)?\}\{-?\d+(?:[.,]\d+)?\}").unwrap());

static FINAL_ANSWER_IHOPE_PREFIX_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)final answer is:?\s*(?:\*\*)?\s*$").unwrap());

static IHOPE_SUFFIX_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^(?:\*\*)?\.?\s?I hope").unwrap());

static FINAL_ANSWER_IS_PREFIX_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?is)final answer.{0,100}?\s+is:?\s*(?:\*\*)?\s*$").unwrap());

static ANSWER_COLON_PREFIX_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?is)answer:.{0,50}?$").unwrap());

static ANSWER_PREFIX_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)answer.{0,50}?$").unwrap());

// Plain expression & number regexes (guaranteed O(n) DFA)
static EXPR_OR_NUM_RE: Lazy<Regex> = Lazy::new(|| {
    let currency = r"[\$€£¥₹₽₪₩₫฿₡₢₣₤₥₦₧₨₭₮₯₰₱₲₳₴₵₶₷₸₺₻₼₾₿]";
    let sign = r"(?:[+\-\u{2212}]\s*)?";
    let number = format!(
        concat!(
            r"(?:",
            r"(?P<integer0>{sign}\d+)(?P<decimal0>,\d{{4,}})|",
            r"(?P<integer1>{sign}[1-9]\d{{0,2}}(?:[ ,]\d{{3}})+)(?P<decimal1>\.\d+)?|",
            r"(?P<integer2>{sign}\d+)(?P<decimal2>[.,]\d+)|",
            r"(?P<decimal3>{sign}\.\d+)|",
            r"(?P<integer3>{sign}\d+)",
            r")(?P<exponent>[eE][+\-]?\d+)?(?P<percent>\s*(?:\\%|%|[Pp]ercent|[Pp]ercentage|[Pp]ct))?"
        ),
        sign = sign
    );
    // Must end in a digit, `,d+` decimal/thousands group, `!`, Unicode superscript digit, `%`/`\%`, or `)` so trailing markdown bold `**` never matches!
    // Allows scientific notation (`1e3+2`), thousands-grouped digits (`1+2,345`, `1 234 + 5`), decimal commas (`1+2,5`),
    // Unicode ops (`3 × 4`, `2·3`, `42 − 10`, `6∕2`), factorial (`5!`), percent (`50\%`), and Unicode exponents (`2¹²`, `2⁻¹²`).
    let sup = r"\u{2070}\u{00B9}\u{00B2}\u{00B3}\u{2074}-\u{2079}";
    let body = format!(
        r"(?:,\d+|[\d\.\s\+\-\u{{2212}}\*×·/\u{{2215}}\u{{2044}}\^\(\)÷eE%!\\\u{{207A}}\u{{207B}}{sup}])*",
        sup = sup
    );
    let expr = format!(
        r"(?P<expr>(?:[+\-\u{{2212}}]\s*)?\(?(?:[+\-\u{{2212}}]\s*)?(?:\d|\.\d){body}(?:[\+\-\u{{2212}}\*×·/\u{{2215}}\u{{2044}}\^\(\)÷]{body}(?:,\d+|[\d\)%!{sup}])|!+|[\u{{207A}}\u{{207B}}]?[{sup}]+))",
        body = body,
        sup = sup
    );
    let prefix = r"(?:^|[\s=])(?:\*\*)?";
    let suffix = r"(?:\*\*)?(?:[.,:\s\)\$]|$)";
    let pat = format!(
        r"(?:(?P<expr_full>{prefix}{expr}{suffix})|(?P<num_full>{prefix}{currency}?{number}(?:\*\*)?))"
    );
    Regex::new(&pat).unwrap()
});

#[derive(Debug, Clone, Copy)]
struct AnchorHints {
    has_final_answer: bool,
    has_answer_word: bool,
    has_gsm8k_anchor: bool,
    trimmed_end: usize,
    gsm8k_min_end: usize,
}

impl AnchorHints {
    fn new(pred: &str, has_final_answer: bool, has_answer_word: bool, has_gsm8k_anchor: bool) -> Self {
        let trimmed = pred.trim_end();
        let trimmed_end = trimmed.len();
        let s = trimmed.strip_suffix('.').unwrap_or(trimmed).trim_end();
        let s = s.strip_suffix("**").unwrap_or(s).trim_end();
        let gsm8k_min_end = s.len();
        Self {
            has_final_answer,
            has_answer_word,
            has_gsm8k_anchor,
            trimmed_end,
            gsm8k_min_end,
        }
    }
}

#[inline]
fn deadline_expired(deadline: Option<std::time::Instant>) -> bool {
    deadline.is_some_and(|dl| std::time::Instant::now() >= dl)
}

#[derive(Debug, Clone, Copy)]
struct RawLatexAtom<'a> {
    start: usize,
    end: usize,
    content: &'a str,
    is_boxed_raw: bool,
    contains_boxed: bool,
    is_percent: bool,
}

/// Fast O(1)-alloc inline buffer for up to 6 connected LaTeX atoms, spilling seamlessly to `Vec` if >6.
#[derive(Debug, Clone)]
enum AtomChain<'a> {
    Inline {
        items: [RawLatexAtom<'a>; 6],
        len: u8,
    },
    Heap(Vec<RawLatexAtom<'a>>),
}

impl<'a> AtomChain<'a> {
    #[inline]
    fn single(atom: RawLatexAtom<'a>) -> Self {
        Self::Inline {
            items: [atom; 6],
            len: 1,
        }
    }

    #[inline]
    fn push(&mut self, atom: RawLatexAtom<'a>) {
        match self {
            Self::Inline { items, len } => {
                if (*len as usize) < 6 {
                    items[*len as usize] = atom;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(8);
                    v.extend_from_slice(&items[..6]);
                    v.push(atom);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(atom),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[RawLatexAtom<'a>] {
        match self {
            Self::Inline { items, len } => &items[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[derive(Debug, Clone)]
struct CandidateMatch<'a> {
    start: usize,
    end: usize,
    priority: i32,
    kind: CandidateKind<'a>,
}

#[derive(Debug, Clone)]
enum CandidateKind<'a> {
    Latex {
        atoms: AtomChain<'a>,
        config: &'a LatexExtractionConfig,
    },
    Expr {
        integer: Option<&'a str>,
        decimal: Option<&'a str>,
        exponent: Option<&'a str>,
        expr_str: Option<&'a str>,
        is_percent: bool,
    },
    String {
        extracted: &'a str,
        lowercase: bool,
    },
}

/// Check if byte at `idx` is escaped by an odd number of preceding backslashes.
#[inline]
fn is_escaped(bytes: &[u8], idx: usize) -> bool {
    let mut count = 0usize;
    let mut i = idx;
    while i > 0 && bytes[i - 1] == b'\\' {
        count += 1;
        i -= 1;
    }
    count % 2 == 1
}

/// Scan `pred` in a single SIMD-accelerated O(n) pass to collect all LaTeX environment spans.
fn scan_latex_atoms<'a>(
    pred: &'a str,
    include_plain_frac: bool,
    deadline: Option<std::time::Instant>,
) -> Result<Vec<RawLatexAtom<'a>>, ()> {
    let bytes = pred.as_bytes();
    let n = bytes.len();
    let mut atoms = Vec::new();
    let mut i = 0;
    let mut no_more_display_dollar = false;
    let mut no_more_display_bracket = false;
    let mut cached_line_end: usize = 0;
    let mut no_close_paren_before: usize = 0;
    let mut iter_count: usize = 0;

    while i < n {
        iter_count += 1;
        if (iter_count & 255) == 0 && deadline_expired(deadline) {
            return Err(());
        }
        // SIMD jump straight to the next `$`, `\`, or `[` (32 bytes/cycle via AVX2/SSE2!)
        let Some(rel) = memchr3(b'$', b'\\', b'[', &bytes[i..]) else {
            break;
        };
        let pos = i + rel;
        let b = bytes[pos];

        // 5. Inline bracket: \s[...]\s (use surrounding whitespace for boundary check only, never in span!)
        if b == b'[' {
            if pos > 0 && bytes[pos - 1].is_ascii_whitespace() && !is_escaped(bytes, pos) {
                let content_start = pos + 1;
                let j = content_start;
                let mut found = None;
                if j < n {
                    if let Some(r2) = memchr3(b']', b'\n', b'[', &bytes[j..]) {
                        let k = j + r2;
                        if bytes[k] == b']' && k + 1 < n && bytes[k + 1].is_ascii_whitespace() {
                            found = Some(k);
                        }
                    }
                }
                if let Some(end_content) = found {
                    if end_content > content_start {
                        let content = &pred[content_start..end_content];
                        let raw_end = end_content + 1;
                        let (end, is_percent) = consume_percent_suffix(pred, raw_end);
                        atoms.push(RawLatexAtom {
                            start: pos,
                            end,
                            content,
                            is_boxed_raw: false,
                            contains_boxed: content.contains("\\boxed{") || content.contains("\\fbox{"),
                            is_percent,
                        });
                        i = end;
                        continue;
                    }
                }
            }
            i = pos + 1;
            continue;
        }

        i = pos;

        // 1. Display dollar: $$...$$
        if !no_more_display_dollar
            && b == b'$'
            && i + 1 < n
            && bytes[i + 1] == b'$'
            && !is_escaped(bytes, i)
        {
            let content_start = i + 2;
            let mut j = content_start;
            let mut found = None;
            while let Some(r2) = memmem::find(&bytes[j..], b"$$") {
                let k = j + r2;
                if !is_escaped(bytes, k) {
                    found = Some(k);
                    break;
                }
                j = k + 1;
            }
            if let Some(end_content) = found {
                if end_content > content_start {
                    let content = &pred[content_start..end_content];
                    let raw_end = end_content + 2;
                    let (end, is_percent) = consume_percent_suffix(pred, raw_end);
                    atoms.push(RawLatexAtom {
                        start: i,
                        end,
                        content,
                        is_boxed_raw: false,
                        contains_boxed: content.contains("\\boxed{") || content.contains("\\fbox{"),
                        is_percent,
                    });
                    i = end;
                    continue;
                }
            } else {
                no_more_display_dollar = true;
            }
            i += 2;
            continue;
        }

        // 2. Display bracket: \[...\]
        if !no_more_display_bracket
            && b == b'\\'
            && i + 1 < n
            && bytes[i + 1] == b'['
            && !is_escaped(bytes, i)
        {
            let content_start = i + 2;
            let mut j = content_start;
            let mut found = None;
            while let Some(r2) = memmem::find(&bytes[j..], b"\\]") {
                let k = j + r2;
                if !is_escaped(bytes, k) {
                    found = Some(k);
                    break;
                }
                j = k + 2;
            }
            if let Some(end_content) = found {
                if end_content > content_start {
                    let content = &pred[content_start..end_content];
                    let raw_end = end_content + 2;
                    let (end, is_percent) = consume_percent_suffix(pred, raw_end);
                    atoms.push(RawLatexAtom {
                        start: i,
                        end,
                        content,
                        is_boxed_raw: false,
                        contains_boxed: content.contains("\\boxed{") || content.contains("\\fbox{"),
                        is_percent,
                    });
                    i = end;
                    continue;
                }
            } else {
                no_more_display_bracket = true;
            }
            i += 2;
            continue;
        }

        // 3. Inline parenthesis: \(...\) (single-line only, with cached line_end & close-absence to stay O(n)!)
        if b == b'\\' && i + 1 < n && bytes[i + 1] == b'(' && !is_escaped(bytes, i) {
            let content_start = i + 2;
            if content_start >= no_close_paren_before {
                if cached_line_end < content_start {
                    cached_line_end = memchr(b'\n', &bytes[content_start..])
                        .map_or(n, |r| content_start + r);
                }
                let line_end = cached_line_end;
                let mut j = content_start;
                let mut found = None;
                while let Some(r2) = memmem::find(&bytes[j..line_end], b"\\)") {
                    let k = j + r2;
                    if !is_escaped(bytes, k) {
                        found = Some(k);
                        break;
                    }
                    j = k + 2;
                }
                if let Some(end_content) = found {
                    if end_content > content_start {
                        let content = &pred[content_start..end_content];
                        let raw_end = end_content + 2;
                        let (end, is_percent) = consume_percent_suffix(pred, raw_end);
                        atoms.push(RawLatexAtom {
                            start: i,
                            end,
                            content,
                            is_boxed_raw: false,
                            contains_boxed: content.contains("\\boxed{") || content.contains("\\fbox{"),
                            is_percent,
                        });
                        i = end;
                        continue;
                    }
                } else {
                    no_close_paren_before = line_end;
                }
            }
            i += 2;
            continue;
        }

        // 4. Inline dollar: $...$ (single-line unless `\begin{`, cached flag so multiline stays O(n))
        if b == b'$'
            && !is_escaped(bytes, i)
            && !(i > 0 && bytes[i - 1].is_ascii_digit())
            && !(i + 1 < n && bytes[i + 1] == b'$')
        {
            let content_start = i + 1;
            let mut j = content_start;
            let mut found = None;
            let mut has_begin = false;
            let mut begin_checked_up_to = content_start;
            while j < n {
                let Some(r2) = memchr2(b'$', b'\n', &bytes[j..]) else {
                    break;
                };
                let k = j + r2;
                if bytes[k] == b'\n' {
                    if !has_begin {
                        let scan_from = begin_checked_up_to.saturating_sub(6).max(content_start);
                        has_begin = memmem::find(&bytes[scan_from..k], b"\\begin{").is_some();
                        begin_checked_up_to = k;
                    }
                    if !has_begin {
                        break;
                    }
                    j = k + 1;
                    continue;
                }
                if !is_escaped(bytes, k) {
                    found = Some(k);
                    break;
                }
                j = k + 1;
            }
            if let Some(end_content) = found {
                if end_content > content_start {
                    let content = &pred[content_start..end_content];
                    let raw_end = end_content + 1;
                    let (end, is_percent) = consume_percent_suffix(pred, raw_end);
                    atoms.push(RawLatexAtom {
                        start: i,
                        end,
                        content,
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

        i += 1;
    }

    // 6. Standalone `\frac{num}{num}` outside already-matched math spans (O(n) cursor scan!)
    if include_plain_frac && memmem::find(bytes, b"\\frac").is_some() {
        let orig_len = atoms.len();
        let mut cursor = 0usize;
        let mut added = false;
        for m in PLAIN_FRAC_RE.find_iter(pred) {
            while cursor < orig_len && atoms[cursor].end <= m.start() {
                cursor += 1;
            }
            let overlaps = cursor < orig_len
                && m.start() >= atoms[cursor].start
                && m.end() <= atoms[cursor].end;
            if !overlaps {
                let (end, is_percent) = consume_percent_suffix(pred, m.end());
                atoms.push(RawLatexAtom {
                    start: m.start(),
                    end,
                    content: m.as_str(),
                    is_boxed_raw: false,
                    contains_boxed: false,
                    is_percent,
                });
                added = true;
            }
        }
        if added {
            atoms.sort_by_key(|a| a.start);
        }
    }

    Ok(atoms)
}

/// Scan for raw `\boxed{...}` / `\fbox{...}` occurrences with balanced braces in a single O(n) stack pass.
fn scan_raw_boxed<'a>(pred: &'a str) -> Option<RawLatexAtom<'a>> {
    let bytes = pred.as_bytes();
    let n = bytes.len();
    if memmem::find(bytes, b"\\boxed{").is_none() && memmem::find(bytes, b"\\fbox{").is_none() {
        return None;
    }
    let mut first_start: Option<usize> = None;
    let mut last_balanced_end: Option<usize> = None;
    let mut inner_first_start: Option<usize> = None;
    let mut inner_last_end: Option<usize> = None;
    let mut stack: Vec<Option<usize>> = Vec::new();
    let mut enclosing_boxed_depth: usize = 0;
    let mut i = 0;
    while i < n {
        match bytes[i] {
            b'\\' => {
                if bytes[i..].starts_with(b"\\boxed{") {
                    stack.push(Some(i));
                    enclosing_boxed_depth += 1;
                    i += 7;
                    continue;
                }
                if bytes[i..].starts_with(b"\\fbox{") {
                    stack.push(Some(i));
                    enclosing_boxed_depth += 1;
                    i += 6;
                    continue;
                }
                i += 2;
                continue;
            }
            b'{' => {
                stack.push(None);
            }
            b'}' => {
                if let Some(opt_start) = stack.pop() {
                    if let Some(cmd_start) = opt_start {
                        enclosing_boxed_depth -= 1;
                        if enclosing_boxed_depth == 0 {
                            if first_start.is_none() {
                                first_start = Some(cmd_start);
                            }
                            last_balanced_end = Some(i + 1);
                        } else {
                            inner_first_start =
                                Some(inner_first_start.map_or(cmd_start, |s| s.min(cmd_start)));
                            inner_last_end =
                                Some(inner_last_end.map_or(i + 1, |e| e.max(i + 1)));
                        }
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    // Recover balanced inner boxes when an outer `\boxed{` is unclosed (`\boxed{broken \boxed{42}`)!
    let (start, end) = match (first_start, last_balanced_end) {
        (Some(s), Some(e)) => (s, e),
        _ => (inner_first_start?, inner_last_end?),
    };
    let content = &pred[start..end];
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

#[inline]
fn consume_percent_suffix(pred: &str, pos: usize) -> (usize, bool) {
    if pos >= pred.len() {
        return (pos, false);
    }
    let rest = pred[pos..].trim_start();
    // Ultra-fast rejection when next non-whitespace byte cannot start `%`, `\%`, `percent`, `pct`
    let first = rest.as_bytes().first().copied().unwrap_or(0);
    if !matches!(first, b'%' | b'\\' | b'p' | b'P') {
        return (pos, false);
    }
    if let Some(m) = PERCENT_SUFFIX_RE.find(&pred[pos..]) {
        (pos + m.end(), true)
    } else {
        (pos, false)
    }
}

/// Group consecutive LaTeX atoms separated by `,`, `and`, `or` (up to 6 atoms, zero per-group Vec mallocs!).
fn group_connected_atoms<'a>(
    pred: &'a str,
    atoms: &[RawLatexAtom<'a>],
    only_boxed: bool,
) -> Vec<(usize, usize, AtomChain<'a>)> {
    let mut groups = Vec::with_capacity(atoms.len());
    let mut i = 0;
    while i < atoms.len() {
        if only_boxed && !atoms[i].contains_boxed {
            i += 1;
            continue;
        }
        let mut chain = AtomChain::single(atoms[i]);
        let start = atoms[i].start;
        let mut end = atoms[i].end;
        let mut j = i + 1;
        while j < atoms.len() {
            if only_boxed && !atoms[j].contains_boxed {
                j += 1;
                continue;
            }
            if end > atoms[j].start {
                break;
            }
            let between = &pred[end..atoms[j].start];
            if between.len() <= 16 {
                if let Some(m) = CONNECTOR_RE.find(between) {
                    if m.end() == between.trim_end().len() {
                        chain.push(atoms[j]);
                        end = atoms[j].end;
                        j += 1;
                        continue;
                    }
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
/// Fast-exits in 1 ns when neither `"answer"` nor `"####"` occurs anywhere in `pred`!
fn anchor_priorities_for_span(
    pred: &str,
    start: usize,
    end: usize,
    prev_span_end: Option<usize>,
    hints: AnchorHints,
) -> Vec<(i32, usize, usize)> {
    if !hints.has_answer_word && !hints.has_gsm8k_anchor {
        return Vec::new();
    }

    let mut out = Vec::new();
    let suffix = &pred[end..];

    if hints.has_gsm8k_anchor && end >= hints.gsm8k_min_end {
        let tail = &pred[end..hints.trimmed_end.max(end)];
        let tail = tail.trim();
        let tail = tail.strip_prefix("**").unwrap_or(tail).trim();
        let tail = tail.strip_suffix('.').unwrap_or(tail).trim();
        if tail.is_empty() {
            let line_start = pred[..start].rfind('\n').map_or(0, |idx| idx + 1);
            let line_pre = pred[line_start..start].trim();
            let line_pre = line_pre.strip_suffix("**").unwrap_or(line_pre).trim();
            if line_pre == "####" {
                let hash_pos = pred[line_start..start].find("####").unwrap_or(0);
                out.push((75, line_start + hash_pos, pred.len()));
            }
        }
    }

    if !hints.has_answer_word {
        return out;
    }

    // Look back at most 160 bytes, and never reach past the previous span's end for non-greedy anchors!
    let min_boundary = prev_span_end.unwrap_or(0);
    let lookback_start = floor_char_boundary(pred, start.saturating_sub(160).max(min_boundary));
    let prefix = &pred[lookback_start..start];

    if hints.has_final_answer {
        if let Some(pm) = FINAL_ANSWER_IHOPE_PREFIX_RE.find(prefix) {
            if let Some(sm) = IHOPE_SUFFIX_RE.find(suffix) {
                out.push((0, lookback_start + pm.start(), end + sm.end()));
            }
        }
        if let Some(pm) = FINAL_ANSWER_IS_PREFIX_RE.find(prefix) {
            out.push((50, lookback_start + pm.start(), end));
        }
    }
    if let Some(pm) = ANSWER_COLON_PREFIX_RE.find(prefix) {
        out.push((100, lookback_start + pm.start(), end));
    }
    if let Some(pm) = ANSWER_PREFIX_RE.find(prefix) {
        out.push((200, lookback_start + pm.start(), end));
    }
    out
}

#[inline]
fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn collect_latex_candidates<'a>(
    pred: &'a str,
    cfg: &'a LatexExtractionConfig,
    hints: AnchorHints,
    deadline: Option<std::time::Instant>,
    out: &mut Vec<CandidateMatch<'a>>,
) -> Result<(), ()> {
    let atoms = scan_latex_atoms(pred, true, deadline)?;
    let groups = group_connected_atoms(pred, &atoms, false);

    let mut prev_end: Option<usize> = None;
    for (idx, (start, end, chain)) in groups.into_iter().enumerate() {
        if (idx & 255) == 0 && deadline_expired(deadline) {
            return Err(());
        }
        let anchors = anchor_priorities_for_span(pred, start, end, prev_end, hints);
        for (prio, astart, aend) in anchors {
            out.push(CandidateMatch {
                start: astart,
                end: aend,
                priority: prio,
                kind: CandidateKind::Latex {
                    atoms: chain.clone(),
                    config: cfg,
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
                    config: cfg,
                },
            });
        }
        prev_end = Some(end);
    }

    if cfg.boxed_match_priority >= 0 && (pred.contains("\\boxed{") || pred.contains("\\fbox{")) {
        let boxed_groups = group_connected_atoms(pred, &atoms, true);
        for (start, end, chain) in boxed_groups {
            out.push(CandidateMatch {
                start,
                end,
                priority: cfg.boxed_match_priority,
                kind: CandidateKind::Latex {
                    atoms: chain,
                    config: cfg,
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
                    atoms: AtomChain::single(raw_boxed),
                    config: cfg,
                },
            });
        }
    }
    Ok(())
}

/// Scan plain numbers & expressions starting at `slice_offset` in `pred`.
fn collect_expr_candidates_from<'a>(
    pred: &'a str,
    slice_offset: usize,
    cfg: &'a ExprExtractionConfig,
    hints: AnchorHints,
    out: &mut Vec<CandidateMatch<'a>>,
) {
    let slice = &pred[slice_offset..];
    // Fast bailout if slice contains no ASCII digits at all
    if !slice.bytes().any(|b| b.is_ascii_digit()) {
        return;
    }

    let mut prev_end: Option<usize> = None;
    for caps in EXPR_OR_NUM_RE.captures_iter(slice) {
        let m = caps.get(0).unwrap();
        let start = slice_offset + m.start();
        let end = slice_offset + m.end();

        // Reject truncated digit prefixes or arithmetic continuations on `num_full` (P1-17):
        if caps.name("num_full").is_some() {
            if pred.as_bytes().get(end).is_some_and(|b| b.is_ascii_digit()) {
                continue;
            }
            if pred[end..].chars().next().is_some_and(|c| {
                matches!(
                    c,
                    '⁰' | '¹' | '²' | '³' | '⁴' | '⁵' | '⁶' | '⁷' | '⁸' | '⁹' | '⁻' | '⁺' | '!'
                )
            }) {
                continue;
            }
            let after_ws = pred[end..].trim_start();
            if after_ws.starts_with("\\%") {
                continue;
            }
            if let Some(first_op) = after_ws.chars().next() {
                if matches!(
                    first_op,
                    '+' | '-' | '\u{2212}' | '*' | '/' | '\u{2215}' | '\u{2044}' | '^' | '×' | '·' | '÷'
                ) {
                    let rest = after_ws[first_op.len_utf8()..].trim_start();
                    let is_markdown_bold = first_op == '*' && after_ws.starts_with("**");
                    if !is_markdown_bold
                        && rest
                            .chars()
                            .next()
                            .is_some_and(|c| c.is_ascii_digit() || c == '.' || c == '(')
                    {
                        continue;
                    }
                }
            }
        }

        // Reject markdown bold delimiters mis-matched as `**` exponentiation (`**2** 3`, `2 **3**`),
        // while preserving valid spaced exponentiation (`2 ** 3`, `**2 ** 3**`).
        // IMPORTANT: index into `slice` (not `pred`), since `em` offsets are slice-relative!
        let expr_match = caps.name("expr");
        let expr_str = expr_match.map(|x| x.as_str());
        if let Some(em) = expr_match {
            let es = em.as_str();
            if es.contains("**") {
                let left_bold = slice[..em.start()].ends_with("**");
                let right_bold = slice[em.end()..].starts_with("**");
                if left_bold != right_bold {
                    continue;
                }
            }
        }

        let integer = caps
            .name("integer0")
            .or_else(|| caps.name("integer1"))
            .or_else(|| caps.name("integer2"))
            .or_else(|| caps.name("integer3"))
            .map(|x| x.as_str());
        let decimal = caps
            .name("decimal0")
            .or_else(|| caps.name("decimal1"))
            .or_else(|| caps.name("decimal2"))
            .or_else(|| caps.name("decimal3"))
            .map(|x| x.as_str());
        let exponent = caps.name("exponent").map(|x| x.as_str());
        let is_percent = caps.name("percent").is_some();

        let followed_by_eq = pred[end..].trim_start().starts_with('=');

        let kind = CandidateKind::Expr {
            integer,
            decimal,
            exponent,
            expr_str,
            is_percent,
        };

        let mut emitted_anchor = false;
        for (prio, astart, aend) in anchor_priorities_for_span(pred, start, end, prev_end, hints) {
            if (prio == 100 || prio == 200) && followed_by_eq {
                continue;
            }
            emitted_anchor = true;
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
        if !followed_by_eq || emitted_anchor {
            prev_end = Some(end);
        }
    }
}

fn collect_string_candidates<'a>(
    pred: &'a str,
    cfg: &StringExtractionConfig,
    out: &mut Vec<CandidateMatch<'a>>,
) {
    if cfg.strings.is_empty() {
        return;
    }
    let mut sorted_strings = cfg.strings.clone();
    sorted_strings.sort_by(|a, b| b.len().cmp(&a.len()));
    let cache_key = (sorted_strings.clone(), cfg.try_extract_without_anchor);

    let compiled: Vec<(Regex, i32)> = {
        let mut guard = STRING_REGEX_CACHE.lock().unwrap();
        if let Some(hit) = guard.get(&cache_key) {
            hit.clone()
        } else {
            let escaped: Vec<String> = sorted_strings.iter().map(|s| regex::escape(s)).collect();
            let keys = format!("(?P<key>{})", escaped.join("|"));

            let ans_prefix = r"(?:^|\s)(?:\*\*)?";
            let ans_suffix = r"(?:\*\*)?(?:\.|,|:|\s|$)";
            let word_end = r"(?:\*\*)?(?:[^a-zA-Z0-9_]|$)";
            let ans_re = format!("{}{}{}", ans_prefix, keys, ans_suffix);
            let ans_start_re = format!(r"^(?:\*\*)?{}{}", keys, ans_suffix);

            let mut patterns: Vec<(String, i32)> = vec![
                (
                    format!(
                        r"(?i:final answer is):?\s*(?:\*\*)?{}(?:\*\*)?\.?\s?I hope",
                        keys
                    ),
                    0,
                ),
                (
                    format!(
                        r"(?is:final answer.{{0,100}}?)\s+is:?\s*(?:\*\*)?{}{}",
                        keys, word_end
                    ),
                    50,
                ),
                (format!(r"(?is:answer):.{{0,50}}?{}", ans_re), 100),
                (format!(r"(?is:answer).{{0,50}}?{}", ans_re), 200),
            ];
            if cfg.try_extract_without_anchor {
                patterns.push((ans_start_re, 250));
                patterns.push((ans_re, 300));
            }
            let built: Vec<(Regex, i32)> = patterns
                .into_iter()
                .filter_map(|(pat, prio)| Regex::new(&pat).ok().map(|re| (re, prio)))
                .collect();
            if guard.len() >= 64 {
                guard.clear();
            }
            guard.insert(cache_key, built.clone());
            built
        }
    };

    for (re, prio) in &compiled {
        let mut search_pos = 0;
        while search_pos <= pred.len() {
            let Some(caps) = re.captures_at(pred, search_pos) else {
                break;
            };
            let m = caps.get(0).unwrap();
            if let Some(k) = caps.name("key") {
                out.push(CandidateMatch {
                    start: m.start(),
                    end: m.end(),
                    priority: *prio,
                    kind: CandidateKind::String {
                        extracted: k.as_str(),
                        lowercase: cfg.lowercase,
                    },
                });
                // Advance to end of key (not end of trailing delimiter) so adjacent choices `"A B"` both match!
                search_pos = k.end().max(search_pos + 1);
            } else {
                search_pos = m.end().max(search_pos + 1);
            }
            while search_pos < pred.len() && !pred.is_char_boundary(search_pos) {
                search_pos += 1;
            }
        }
    }
}

/// Canonicalize space-grouped thousands (`1 234 + 5` -> `1234 + 5`), comma thousands (`1+1,000,000`,
/// `1+1,234.5`), and European decimal commas (`1+2,5` -> `1+2.5`) across complete numeric literals.
fn canonicalize_plain_expr_numbers(s: &str) -> String {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_digit() {
            let num_start = i;
            let prev_is_dot = num_start > 0 && bytes[num_start - 1] == b'.';
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let lead_digits = i - num_start;

            // Case 1: Space-separated thousands groups `[1-9]\d{0,2}(?: \d{3})+`
            if !prev_is_dot
                && lead_digits >= 1
                && lead_digits <= 3
                && bytes[num_start] != b'0'
                && i + 4 <= n
                && bytes[i] == b' '
                && bytes[i + 1].is_ascii_digit()
                && bytes[i + 2].is_ascii_digit()
                && bytes[i + 3].is_ascii_digit()
                && !(i + 4 < n && bytes[i + 4].is_ascii_digit())
            {
                out.push_str(&s[num_start..i]);
                while i + 4 <= n
                    && bytes[i] == b' '
                    && bytes[i + 1].is_ascii_digit()
                    && bytes[i + 2].is_ascii_digit()
                    && bytes[i + 3].is_ascii_digit()
                    && !(i + 4 < n && bytes[i + 4].is_ascii_digit())
                {
                    out.push_str(&s[i + 1..i + 4]);
                    i += 4;
                }
                continue;
            }

            // Case 2: Consume ALL comma-separated digit groups belonging to this literal before deciding
            if !prev_is_dot && i + 1 < n && bytes[i] == b',' && bytes[i + 1].is_ascii_digit() {
                let mut groups: Vec<(usize, usize)> = Vec::new();
                let mut j = i;
                while j + 1 < n && bytes[j] == b',' && bytes[j + 1].is_ascii_digit() {
                    let g_start = j + 1;
                    let mut g_end = g_start;
                    while g_end < n && bytes[g_end].is_ascii_digit() {
                        g_end += 1;
                    }
                    groups.push((g_start, g_end));
                    j = g_end;
                }
                let has_trailing_dot = j < n && bytes[j] == b'.';
                let all_len_3 = groups.iter().all(|&(a, b)| b - a == 3);
                let is_thousands = all_len_3 && lead_digits <= 3 && bytes[num_start] != b'0';

                out.push_str(&s[num_start..i]);
                if is_thousands {
                    // Valid thousands literal (`1,000,000`, `1,234.5`, `2,345`) -> strip all commas!
                    for (a, b) in groups {
                        out.push_str(&s[a..b]);
                    }
                    i = j;
                } else if groups.len() == 1 && !has_trailing_dot {
                    // Single non-thousands comma without trailing `.` (`2,5`, `0,25`, `1,2345`) -> decimal `.`
                    let (a, b) = groups[0];
                    out.push('.');
                    out.push_str(&s[a..b]);
                    i = j;
                } else {
                    // Ambiguous/malformed comma sequence: preserve verbatim
                    out.push_str(&s[i..j]);
                    i = j;
                }
                continue;
            }

            out.push_str(&s[num_start..i]);
            continue;
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn parse_latex_with_last_eq_fallback(latex: &str, budget: &BudgetConfig) -> Option<Expr> {
    match parse_latex_expr(latex, budget) {
        Ok(expr) => return Some(expr),
        Err(crate::lexer::ParseError::BudgetExceeded(_)) => return None,
        Err(_) => {}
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
    cand: &CandidateMatch<'_>,
    budget: &BudgetConfig,
) -> (Option<ParsedItem>, String) {
    match &cand.kind {
        CandidateKind::Latex { atoms, config } => {
            let atoms = atoms.as_slice();
            let mut exprs: Vec<Option<Expr>> = Vec::with_capacity(atoms.len());
            let mut strs: Vec<String> = Vec::with_capacity(atoms.len());

            for atom in atoms {
                let mut norm_cfg = config.normalization_config.clone();
                if atom.is_boxed_raw {
                    norm_cfg.boxed = BoxedMode::Last;
                }
                let normalized = normalize_latex(atom.content, &norm_cfg);
                // Deduplicate percent suffix consistently across both fallback string and AST (`$50\%$ percent`)
                let add_percent = atom.is_percent && !normalized.ends_with('%');
                if add_percent {
                    strs.push(format!("{}%", normalized));
                } else {
                    strs.push(normalized.clone());
                }

                if normalized.is_empty() {
                    exprs.push(None);
                    continue;
                }

                let parsed = parse_latex_with_last_eq_fallback(&normalized, budget).map(|e| {
                    let e = simplify_basic(e, budget);
                    if add_percent {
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

            if exprs.len() > 1 {
                if exprs.iter().all(|e| e.is_some()) {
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
                // Incomplete connected answer (`$1$ and $\zzz$`): reject instead of collapsing to first atom!
                return (None, strs.join(" and "));
            }

            let first_expr = exprs.into_iter().next().flatten().map(ParsedItem::Expr);
            let first_str = strs.into_iter().next().unwrap_or_default();
            (first_expr, first_str)
        }

        CandidateKind::Expr {
            integer,
            decimal,
            exponent,
            expr_str,
            is_percent,
        } => {
            if integer.is_some() || decimal.is_some() {
                let raw_int_s = integer.unwrap_or("");
                let raw_dec_s = decimal.unwrap_or("");

                let raw_int = if raw_int_s.contains(['\u{2212}', ',', ' ', '\t', '\n', '\r']) {
                    raw_int_s
                        .replace('\u{2212}', "-")
                        .replace([',', ' ', '\t', '\n', '\r'], "")
                } else {
                    raw_int_s.to_string()
                };
                let mut dec_part = if raw_dec_s.contains(['\u{2212}', ',', ' ', '\t', '\n', '\r']) {
                    raw_dec_s
                        .replace('\u{2212}', "-")
                        .replace(',', ".")
                        .replace([' ', '\t', '\n', '\r'], "")
                } else {
                    raw_dec_s.to_string()
                };

                let (neg, digits_str) = if let Some(rest) = raw_int.strip_prefix('-') {
                    (true, rest)
                } else if let Some(rest) = raw_int.strip_prefix('+') {
                    (false, rest)
                } else if raw_int.is_empty() && dec_part.starts_with('-') {
                    dec_part = dec_part[1..].to_string();
                    (true, "")
                } else if raw_int.is_empty() && dec_part.starts_with('+') {
                    dec_part = dec_part[1..].to_string();
                    (false, "")
                } else {
                    (false, raw_int.as_str())
                };

                let stripped = digits_str.trim_start_matches('0');
                let int_part = if stripped.is_empty() {
                    if neg && (!dec_part.is_empty() || exponent.is_some()) {
                        "-0".to_string()
                    } else {
                        "0".to_string()
                    }
                } else if neg {
                    format!("-{}", stripped)
                } else {
                    stripped.to_string()
                };

                let exp_part = exponent.unwrap_or("");
                let number_str = format!("{}{}{}", int_part, dec_part, exp_part);
                let fallback_str = if *is_percent {
                    format!("{}%", number_str)
                } else {
                    number_str.clone()
                };

                let max_int_digits = (budget.max_bigint_bits as usize / 3).max(16);
                let num_expr = if dec_part.is_empty() && exp_part.is_empty() {
                    if int_part.len() <= max_int_digits + 1 {
                        int_part
                            .parse::<BigInt>()
                            .ok()
                            .filter(|b| b.bits() <= budget.max_bigint_bits)
                            .map(Expr::Int)
                    } else {
                        None
                    }
                } else if number_str.len() <= 512 {
                    number_str
                        .parse::<f64>()
                        .ok()
                        .filter(|f| f.is_finite())
                        .map(|f| Expr::Float(f, number_str.clone()))
                } else {
                    None
                };

                let wrapped = num_expr.map(|e| {
                    let e = if *is_percent {
                        Expr::Percent(Box::new(e))
                    } else {
                        e
                    };
                    ParsedItem::Expr(e)
                });
                return (wrapped, fallback_str);
            }

            if let Some(es) = expr_str {
                let cleaned = canonicalize_plain_expr_numbers(
                    &es.replace('\n', " ")
                        .replace('\u{2212}', "-")
                        .replace('^', "**")
                        .replace(['×', '·'], "*")
                        .replace(['÷', '\u{2215}', '\u{2044}'], "/")
                        .replace("\\%", "%"),
                );
                let parsed = parse_plain_expr(&cleaned, budget)
                    .ok()
                    .map(|e| ParsedItem::Expr(simplify_basic(e, budget)));
                return (parsed, es.to_string());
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
                (*extracted).to_string()
            };
            (Some(ParsedItem::Str(parsed)), (*extracted).to_string())
        }
    }
}

/// Fast SIMD-accelerated case-insensitive ASCII substring check (`memchr2` on first byte).
#[inline]
fn contains_ascii_ci(haystack: &str, needle_lower: &[u8]) -> bool {
    let hb = haystack.as_bytes();
    let nl = needle_lower.len();
    if nl == 0 || hb.len() < nl {
        return false;
    }
    let first_lo = needle_lower[0];
    let first_hi = first_lo.to_ascii_uppercase();
    let limit = hb.len() - nl + 1;
    let mut i = 0;
    while i < limit {
        let Some(rel) = memchr2(first_lo, first_hi, &hb[i..limit]) else {
            return false;
        };
        let pos = i + rel;
        if hb[pos + 1..pos + nl]
            .iter()
            .zip(&needle_lower[1..])
            .all(|(a, b)| a.to_ascii_lowercase() == *b)
        {
            return true;
        }
        i = pos + 1;
    }
    false
}

/// Ultra-fast direct integer parser honoring configured safety budgets.
#[inline]
fn try_parse_fast_i64(s: &str, budget: &BudgetConfig) -> Option<Expr> {
    let t = s.trim();
    if t.is_empty()
        || t.len() > 18
        || t.len() > budget.max_latex_bytes
        || budget.max_tokens == 0
        || budget.max_ast_nodes == 0
    {
        return None;
    }
    let b = t.as_bytes();
    let start = if b[0] == b'-' || b[0] == b'+' { 1 } else { 0 };
    if start >= b.len() {
        return None;
    }
    if b[start..].iter().all(|c| c.is_ascii_digit()) {
        if let Ok(v) = t.parse::<i64>() {
            let bits = (64 - v.unsigned_abs().leading_zeros()) as u64;
            if bits > budget.max_bigint_bits {
                return None;
            }
            return Some(Expr::int(v));
        }
    }
    None
}

/// Top-level extraction + parsing entry point mirroring `math_verify.parse(...)`.
/// Uses priority-aware lazy scanning and zero-copy fast paths for single `$...$`,
/// boxed `\boxed{...}`, and terminal GSM8K `#### <answer>` responses.
pub fn extract_and_parse(
    pred: &str,
    targets: &[ExtractionTarget],
    fallback_mode: FallbackMode,
    extraction_mode: ExtractionMode,
    budget: &BudgetConfig,
) -> Vec<ParsedItem> {
    extract_and_parse_with_deadline(pred, targets, fallback_mode, extraction_mode, budget, None)
        .unwrap_or_default()
}

/// Cooperative deadline-aware extraction + parsing entry point (honors `parsing_timeout`).
pub fn extract_and_parse_with_deadline(
    pred: &str,
    targets: &[ExtractionTarget],
    fallback_mode: FallbackMode,
    extraction_mode: ExtractionMode,
    budget: &BudgetConfig,
    deadline: Option<std::time::Instant>,
) -> Result<Vec<ParsedItem>, ()> {
    if deadline_expired(deadline) {
        return Err(());
    }
    let has_string_target = targets
        .iter()
        .any(|t| matches!(t, ExtractionTarget::String(_)));

    // Fast path A: pure single `$<expr>$` input (covers ~98% of gold answers in ~0.3-1 us!)
    if !has_string_target && pred.len() >= 3 && pred.len() <= 512 {
        let b = pred.as_bytes();
        if b[0] == b'$' && b[b.len() - 1] == b'$' && b[1] != b'$' && !is_escaped(b, b.len() - 1) {
            let inner = &pred[1..pred.len() - 1];
            if memchr(b'$', inner.as_bytes()).is_none()
                && (memchr(b'\n', inner.as_bytes()).is_none() || inner.contains("\\begin{"))
            {
                if let Some(cfg) = targets.iter().find_map(|t| match t {
                    ExtractionTarget::Latex(c) if c.try_extract_without_anchor => Some(c),
                    _ => None,
                }) {
                    // Instant integer short-circuit: `$42$`, `$-17$` -> 0 regexes, 0 lexer, 0 parser!
                    if let Some(fast_int) = try_parse_fast_i64(inner, budget) {
                        let mut out = Vec::with_capacity(2);
                        out.push(ParsedItem::Expr(fast_int));
                        if fallback_mode == FallbackMode::FirstMatch {
                            out.push(ParsedItem::Str(inner.trim().to_string()));
                        }
                        return Ok(out);
                    }
                    let normalized = normalize_latex(inner, &cfg.normalization_config);
                    if !normalized.is_empty() {
                        if let Some(expr) = parse_latex_with_last_eq_fallback(&normalized, budget) {
                            let simplified = simplify_basic(expr, budget);
                            let mut out = Vec::with_capacity(2);
                            out.push(ParsedItem::Expr(simplified));
                            if fallback_mode == FallbackMode::FirstMatch {
                                out.push(ParsedItem::Str(normalized));
                            }
                            return Ok(out);
                        }
                    }
                }
            }
        }
    }

    let has_final_answer = contains_ascii_ci(pred, b"final answer");
    let has_boxed_token =
        memmem::find(pred.as_bytes(), b"\\boxed{").is_some()
            || memmem::find(pred.as_bytes(), b"\\fbox{").is_some();

    // Fast path B: `\boxed{}` / `\fbox{}` when no competing higher-priority anchor exists
    if !has_string_target && has_boxed_token && !has_final_answer {
        let mut prio_boxed: Vec<CandidateMatch<'_>> = Vec::new();
        for target in targets {
            if let ExtractionTarget::Latex(cfg) = target {
                if cfg.boxed_match_priority >= 0 && cfg.boxed_match_priority <= 50 {
                    let atoms = scan_latex_atoms(pred, false, deadline)?;
                    for (start, end, chain) in group_connected_atoms(pred, &atoms, true) {
                        prio_boxed.push(CandidateMatch {
                            start,
                            end,
                            priority: cfg.boxed_match_priority,
                            kind: CandidateKind::Latex {
                                atoms: chain,
                                config: cfg,
                            },
                        });
                    }
                    if let Some(raw_boxed) = scan_raw_boxed(pred) {
                        prio_boxed.push(CandidateMatch {
                            start: raw_boxed.start,
                            end: raw_boxed.end,
                            priority: cfg.boxed_match_priority,
                            kind: CandidateKind::Latex {
                                atoms: AtomChain::single(raw_boxed),
                                config: cfg,
                            },
                        });
                    }
                }
            }
        }
        if !prio_boxed.is_empty() {
            prio_boxed.sort_by(|a, b| {
                a.priority
                    .cmp(&b.priority)
                    .then_with(|| b.end.cmp(&a.end))
                    .then_with(|| a.start.cmp(&b.start))
            });
            let mut extracted = Vec::new();
            let mut first_fb: Option<String> = None;
            for cand in &prio_boxed {
                if deadline_expired(deadline) {
                    return Err(());
                }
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
                return Ok(extracted);
            }
        }
    }

    let has_gsm8k_anchor = memmem::find(pred.as_bytes(), b"####").is_some();

    // Fast path C: Terminal GSM8K `#### <answer>` line when no higher-priority anchor exists
    let has_expr_target = targets
        .iter()
        .any(|t| matches!(t, ExtractionTarget::Expr(_)));
    if !has_string_target && !has_boxed_token && !has_final_answer && has_gsm8k_anchor {
        let trimmed_end = pred.trim_end();
        let line_start = trimmed_end.rfind('\n').map_or(0, |idx| idx + 1);
        let last_line = &pred[line_start..];
        let after_hashes = last_line.trim_start().strip_prefix("####");
        if let Some(rest) = after_hashes {
            // Ultra-fast integer short-circuit ONLY when an Expr target is configured!
            let rest_trim = rest.trim().trim_end_matches('.');
            if has_expr_target {
                if let Some(fast_int) = try_parse_fast_i64(rest_trim, budget) {
                    let mut out = Vec::with_capacity(2);
                    out.push(ParsedItem::Expr(fast_int));
                    if fallback_mode == FallbackMode::FirstMatch {
                        let neg = rest_trim.starts_with('-');
                        let digits = rest_trim
                            .trim_start_matches(['+', '-'])
                            .trim_start_matches('0');
                        let fb = if digits.is_empty() {
                            "0".to_string()
                        } else if neg {
                            format!("-{}", digits)
                        } else {
                            digits.to_string()
                        };
                        out.push(ParsedItem::Str(fb));
                    }
                    return Ok(out);
                }
            }
            let line_hints = AnchorHints::new(last_line, false, false, true);
            let mut gsm_cands: Vec<CandidateMatch<'_>> = Vec::new();
            for target in targets {
                match target {
                    ExtractionTarget::Latex(cfg) => {
                        collect_latex_candidates(last_line, cfg, line_hints, deadline, &mut gsm_cands)?;
                    }
                    ExtractionTarget::Expr(cfg) => {
                        collect_expr_candidates_from(last_line, 0, cfg, line_hints, &mut gsm_cands);
                    }
                    ExtractionTarget::String(_) => {}
                }
            }
            gsm_cands.retain(|c| c.priority == 75);
            if !gsm_cands.is_empty() {
                gsm_cands.sort_by(|a, b| b.end.cmp(&a.end).then_with(|| a.start.cmp(&b.start)));
                let mut extracted = Vec::new();
                let mut first_fb: Option<String> = None;
                for cand in &gsm_cands {
                    if deadline_expired(deadline) {
                        return Err(());
                    }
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
                    return Ok(extracted);
                }
            }
        }
    }

    let has_answer_word = has_final_answer || contains_ascii_ci(pred, b"answer");
    let hints = AnchorHints::new(pred, has_final_answer, has_answer_word, has_gsm8k_anchor);

    let mut candidates: Vec<CandidateMatch<'_>> = Vec::new();
    let mut expr_targets: Vec<&ExprExtractionConfig> = Vec::new();
    for target in targets {
        match target {
            ExtractionTarget::Latex(cfg) => {
                collect_latex_candidates(pred, cfg, hints, deadline, &mut candidates)?;
            }
            ExtractionTarget::Expr(cfg) => expr_targets.push(cfg),
            ExtractionTarget::String(cfg) => collect_string_candidates(pred, cfg, &mut candidates),
        }
    }

    let best_expr_possible_prio = if expr_targets.is_empty() {
        i32::MAX
    } else if has_final_answer {
        0
    } else if has_gsm8k_anchor {
        75
    } else if has_answer_word {
        100
    } else if expr_targets.iter().any(|c| c.try_extract_without_anchor) {
        300
    } else {
        i32::MAX
    };

    let mut expr_collected_full = false;
    let mut by_priority: BTreeMap<i32, Vec<CandidateMatch<'_>>> = BTreeMap::new();
    for c in candidates {
        by_priority.entry(c.priority).or_default().push(c);
    }

    let mut extracted_predictions: Vec<ParsedItem> = Vec::new();
    let mut fallbacks: Vec<String> = Vec::new();
    let mut match_found = false;

    let mut visited_prio = i32::MIN;
    loop {
        let next_existing_prio = by_priority
            .range((std::ops::Bound::Excluded(visited_prio), std::ops::Bound::Unbounded))
            .next()
            .map(|(&p, _)| p);

        // Tail-only optimization at priority 300: when no anchors exist and LaTeX candidates already
        // exist at prio 300, check ONLY the rightmost LaTeX candidate (plus any Expr further right).
        // If that rightmost candidate fails to parse, fall back to full Expr scan so an Expr inside
        // the failed rightmost LaTeX span still beats earlier LaTeX spans (exact parity!).
        if !expr_collected_full
            && !expr_targets.is_empty()
            && best_expr_possible_prio == 300
            && next_existing_prio == Some(300)
        {
            let mut latex_group = by_priority.remove(&300).unwrap();
            latex_group.sort_by(|a, b| b.end.cmp(&a.end).then_with(|| a.start.cmp(&b.start)));
            let max_latex_end = latex_group.first().map_or(0, |c| c.end);
            if max_latex_end > 0 {
                // Collect only Expr candidates strictly to the right of max_latex_end
                let mut head_cands: Vec<CandidateMatch<'_>> = Vec::new();
                if pred[max_latex_end..].bytes().any(|b| b.is_ascii_digit()) {
                    let tail_start = floor_char_boundary(pred, max_latex_end.saturating_sub(2));
                    let mut tail_cands = Vec::new();
                    for cfg in &expr_targets {
                        collect_expr_candidates_from(pred, tail_start, cfg, hints, &mut tail_cands);
                    }
                    for c in tail_cands {
                        if c.priority == 300 && c.end > max_latex_end {
                            head_cands.push(c);
                        }
                    }
                }
                head_cands.sort_by(|a, b| b.end.cmp(&a.end).then_with(|| a.start.cmp(&b.start)));

                // Try strictly-rightmost tail Exprs first, then the single rightmost LaTeX candidate
                let mut head_resolved = false;
                for cand in &head_cands {
                    let (parsed, str_fallback) = evaluate_candidate(cand, budget);
                    match_found = true;
                    if !str_fallback.is_empty() {
                        fallbacks.push(str_fallback);
                    }
                    if let Some(item) = parsed {
                        extracted_predictions.push(item);
                        head_resolved = true;
                        break;
                    }
                    if extraction_mode == ExtractionMode::FirstMatch {
                        head_resolved = true;
                        break;
                    }
                }
                if !head_resolved {
                    let top_latex = &latex_group[0];
                    let (parsed, str_fallback) = evaluate_candidate(top_latex, budget);
                    match_found = true;
                    if !str_fallback.is_empty() {
                        fallbacks.push(str_fallback);
                    }
                    if let Some(item) = parsed {
                        extracted_predictions.push(item);
                        head_resolved = true;
                    } else if extraction_mode == ExtractionMode::FirstMatch {
                        head_resolved = true;
                    }
                }
                if head_resolved {
                    break;
                }

                // Rightmost LaTeX candidate failed to parse: run full Expr scan and merge with remaining LaTeX!
                expr_collected_full = true;
                latex_group.remove(0);
                let mut expr_cands = Vec::new();
                for cfg in &expr_targets {
                    collect_expr_candidates_from(pred, 0, cfg, hints, &mut expr_cands);
                }
                for c in latex_group {
                    by_priority.entry(c.priority).or_default().push(c);
                }
                for c in expr_cands {
                    if c.end <= max_latex_end {
                        by_priority.entry(c.priority).or_default().push(c);
                    }
                }
                continue;
            }
        }

        let should_collect_expr = !expr_collected_full
            && !expr_targets.is_empty()
            && match next_existing_prio {
                Some(p) => best_expr_possible_prio <= p,
                None => best_expr_possible_prio < i32::MAX,
            };

        if should_collect_expr {
            expr_collected_full = true;
            let mut expr_cands = Vec::new();
            for cfg in &expr_targets {
                collect_expr_candidates_from(pred, 0, cfg, hints, &mut expr_cands);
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
        group.sort_by(|a, b| b.end.cmp(&a.end).then_with(|| a.start.cmp(&b.start)));

        for cand in &group {
            if deadline_expired(deadline) {
                return Err(());
            }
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

    Ok(extracted_predictions)
}
