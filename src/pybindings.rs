//! PyO3 Python bindings exposing drop-in `parse`, `verify`, `verify_batch`, and `parse_and_verify_batch`.

use crate::ast::{Expr, ParsedItem};
use crate::config::{
    BoxedMode, BudgetConfig, ExprExtractionConfig, ExtractionMode, ExtractionTarget, FallbackMode,
    LatexExtractionConfig, NormalizationConfig, StringExtractionConfig, VerifyConfig,
};
use crate::extractor::extract_and_parse;
use crate::verifier::{expr_eq, verify_items, verify_items_checked};
use num_bigint::BigInt;
use pyo3::create_exception;
use pyo3::exceptions::{PyBaseException, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyInt, PyList, PyString};
use rayon::prelude::*;
use std::time::{Duration, Instant};

create_exception!(_math_verify_rs, TimeoutException, PyBaseException);

/// Opaque, fast Rust mathematical expression exposed to Python.
#[pyclass(name = "MathExpr", frozen)]
#[derive(Debug, Clone)]
pub struct PyMathExpr {
    pub inner: Expr,
}

#[pymethods]
impl PyMathExpr {
    fn __repr__(&self) -> String {
        format!("MathExpr({})", self.inner)
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> bool {
        let cfg = VerifyConfig::default();
        if let Ok(other_expr) = other.extract::<PyRef<'_, PyMathExpr>>() {
            let a = self.inner.clone();
            let b = other_expr.inner.clone();
            return py.allow_threads(|| expr_eq(&a, &b, &cfg, 0));
        }
        // Reject Python containers, strings, bytes, and booleans (`MathExpr(1) == [1]` must be False!)
        if other.is_instance_of::<PyBool>()
            || other.is_instance_of::<PyString>()
            || other.is_instance_of::<PyList>()
            || other.is_instance_of::<pyo3::types::PyTuple>()
            || other.is_instance_of::<pyo3::types::PyDict>()
            || other.is_instance_of::<pyo3::types::PySet>()
            || other.is_instance_of::<pyo3::types::PyFrozenSet>()
            || other.is_instance_of::<pyo3::types::PyBytes>()
        {
            return false;
        }
        // Share exact conversion logic with `verify()` (handles `Decimal`, `Fraction`, `int` subclasses, `float`)
        match py_single_to_parsed_item(other, &cfg.budget) {
            Ok(ParsedItem::Expr(b)) => {
                let a = self.inner.clone();
                py.allow_threads(|| expr_eq(&a, &b, &cfg, 0))
            }
            _ => false,
        }
    }
}

#[pyclass(name = "NormalizationConfig", frozen)]
#[derive(Debug, Clone)]
pub struct PyNormalizationConfig {
    pub inner: NormalizationConfig,
}

#[pymethods]
impl PyNormalizationConfig {
    #[new]
    #[pyo3(signature = (
        basic_latex = true,
        units = false,
        malformed_operators = false,
        nits = false,
        boxed = None,
        equations = false
    ))]
    fn new(
        basic_latex: bool,
        units: bool,
        malformed_operators: bool,
        nits: bool,
        boxed: Option<&Bound<'_, PyAny>>,
        equations: bool,
    ) -> PyResult<Self> {
        let boxed_mode = match boxed {
            None => BoxedMode::All,
            Some(obj) => {
                if let Ok(b) = obj.extract::<bool>() {
                    if b { BoxedMode::All } else { BoxedMode::None }
                } else if let Ok(s) = obj.extract::<String>() {
                    match s.as_str() {
                        "all" => BoxedMode::All,
                        "last" => BoxedMode::Last,
                        "none" => BoxedMode::None,
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "invalid boxed mode: {}",
                                s
                            )));
                        }
                    }
                } else {
                    return Err(PyValueError::new_err("boxed must be str or bool"));
                }
            }
        };
        Ok(Self {
            inner: NormalizationConfig {
                basic_latex,
                units,
                malformed_operators,
                nits,
                boxed: boxed_mode,
                equations,
            },
        })
    }

    #[getter]
    fn basic_latex(&self) -> bool {
        self.inner.basic_latex
    }
    #[getter]
    fn units(&self) -> bool {
        self.inner.units
    }
    #[getter]
    fn malformed_operators(&self) -> bool {
        self.inner.malformed_operators
    }
    #[getter]
    fn nits(&self) -> bool {
        self.inner.nits
    }
    #[getter]
    fn boxed(&self) -> &'static str {
        match self.inner.boxed {
            BoxedMode::All => "all",
            BoxedMode::Last => "last",
            BoxedMode::None => "none",
        }
    }
    #[getter]
    fn equations(&self) -> bool {
        self.inner.equations
    }
}

#[pyclass(name = "LatexExtractionConfig", frozen)]
#[derive(Debug, Clone)]
pub struct PyLatexExtractionConfig {
    pub inner: LatexExtractionConfig,
}

#[pymethods]
impl PyLatexExtractionConfig {
    #[new]
    #[pyo3(signature = (
        try_extract_without_anchor = true,
        boxed_match_priority = 50,
        normalization_config = None
    ))]
    fn new(
        try_extract_without_anchor: bool,
        boxed_match_priority: i32,
        normalization_config: Option<PyNormalizationConfig>,
    ) -> Self {
        Self {
            inner: LatexExtractionConfig {
                try_extract_without_anchor,
                boxed_match_priority,
                normalization_config: normalization_config
                    .map(|c| c.inner)
                    .unwrap_or_default(),
            },
        }
    }

    #[getter]
    fn try_extract_without_anchor(&self) -> bool {
        self.inner.try_extract_without_anchor
    }
    #[getter]
    fn boxed_match_priority(&self) -> i32 {
        self.inner.boxed_match_priority
    }
    #[getter]
    fn normalization_config(&self) -> PyNormalizationConfig {
        PyNormalizationConfig {
            inner: self.inner.normalization_config.clone(),
        }
    }
}

#[pyclass(name = "ExprExtractionConfig", frozen)]
#[derive(Debug, Clone)]
pub struct PyExprExtractionConfig {
    pub inner: ExprExtractionConfig,
}

#[pymethods]
impl PyExprExtractionConfig {
    #[new]
    #[pyo3(signature = (try_extract_without_anchor = true))]
    fn new(try_extract_without_anchor: bool) -> Self {
        Self {
            inner: ExprExtractionConfig {
                try_extract_without_anchor,
            },
        }
    }

    #[getter]
    fn try_extract_without_anchor(&self) -> bool {
        self.inner.try_extract_without_anchor
    }
}

#[pyclass(name = "StringExtractionConfig", frozen)]
#[derive(Debug, Clone)]
pub struct PyStringExtractionConfig {
    pub inner: StringExtractionConfig,
}

#[pymethods]
impl PyStringExtractionConfig {
    #[new]
    #[pyo3(signature = (
        strings = None,
        try_extract_without_anchor = true,
        lowercase = true
    ))]
    fn new(
        strings: Option<Vec<String>>,
        try_extract_without_anchor: bool,
        lowercase: bool,
    ) -> Self {
        Self {
            inner: StringExtractionConfig {
                strings: strings.unwrap_or_else(|| {
                    vec!["A".into(), "B".into(), "C".into(), "D".into()]
                }),
                try_extract_without_anchor,
                lowercase,
            },
        }
    }

    #[getter]
    fn strings(&self) -> Vec<String> {
        self.inner.strings.clone()
    }
    #[getter]
    fn try_extract_without_anchor(&self) -> bool {
        self.inner.try_extract_without_anchor
    }
    #[getter]
    fn lowercase(&self) -> bool {
        self.inner.lowercase
    }
}

fn extract_targets(extraction_config: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<ExtractionTarget>> {
    let Some(seq) = extraction_config else {
        return Ok(vec![
            ExtractionTarget::Latex(LatexExtractionConfig::default()),
            ExtractionTarget::Expr(ExprExtractionConfig::default()),
        ]);
    };

    let mut targets = Vec::new();
    for item in seq.try_iter()? {
        let obj = item?;
        if let Ok(l) = obj.extract::<PyRef<'_, PyLatexExtractionConfig>>() {
            targets.push(ExtractionTarget::Latex(l.inner.clone()));
        } else if let Ok(e) = obj.extract::<PyRef<'_, PyExprExtractionConfig>>() {
            targets.push(ExtractionTarget::Expr(e.inner.clone()));
        } else if let Ok(s) = obj.extract::<PyRef<'_, PyStringExtractionConfig>>() {
            targets.push(ExtractionTarget::String(s.inner.clone()));
        } else {
            return Err(PyValueError::new_err(
                "extraction_config elements must be LatexExtractionConfig, ExprExtractionConfig, or StringExtractionConfig",
            ));
        }
    }
    Ok(targets)
}

fn parse_fallback_mode(s: &str) -> PyResult<FallbackMode> {
    match s {
        "first_match" => Ok(FallbackMode::FirstMatch),
        "no_fallback" => Ok(FallbackMode::NoFallback),
        _ => Err(PyValueError::new_err(format!("invalid fallback_mode: {}", s))),
    }
}

fn parse_extraction_mode(s: &str) -> PyResult<ExtractionMode> {
    match s {
        "any_match" => Ok(ExtractionMode::AnyMatch),
        "first_match" => Ok(ExtractionMode::FirstMatch),
        _ => Err(PyValueError::new_err(format!(
            "invalid extraction_mode: {}",
            s
        ))),
    }
}

fn parsed_item_to_py(py: Python<'_>, item: ParsedItem) -> PyResult<PyObject> {
    match item {
        ParsedItem::Expr(e) => Ok(Py::new(py, PyMathExpr { inner: e })?.into_any()),
        ParsedItem::Str(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
    }
}

fn py_to_parsed_items(obj: &Bound<'_, PyAny>, budget: &BudgetConfig) -> PyResult<Vec<ParsedItem>> {
    if let Ok(list) = obj.downcast::<PyList>() {
        // Snapshot element references before invoking any user `__str__` that could mutate `list`!
        let snapshot: Vec<Bound<'_, PyAny>> = list.iter().collect();
        let mut out = Vec::with_capacity(snapshot.len());
        for item in &snapshot {
            out.push(py_single_to_parsed_item(item, budget)?);
        }
        return Ok(out);
    }
    Ok(vec![py_single_to_parsed_item(obj, budget)?])
}

/// Extract an exact `BigInt` from a Python `int` (or `int` subclass) by invoking the built-in
/// `int.bit_length` and `int.to_bytes` descriptors directly — immune to subclass overrides and
/// CPython's 4,300-digit decimal string limit!
fn py_int_to_bigint(obj: &Bound<'_, PyAny>, max_bits: u64) -> PyResult<BigInt> {
    if let Ok(v) = obj.extract::<i64>() {
        return Ok(BigInt::from(v));
    }
    let py = obj.py();
    let int_type = py.get_type::<PyInt>();
    let bit_len: usize = int_type.call_method1("bit_length", (obj,))?.extract()?;
    if (bit_len as u64) > max_bits {
        return Err(PyValueError::new_err(
            "integer exceeds max_bigint_bits budget",
        ));
    }
    let byte_len = (bit_len + 8) / 8;
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("signed", true)?;
    let py_bytes = int_type.call_method("to_bytes", (obj, byte_len, "big"), Some(&kwargs))?;
    let raw: &[u8] = py_bytes.extract()?;
    Ok(BigInt::from_signed_bytes_be(raw))
}

fn py_single_to_parsed_item(obj: &Bound<'_, PyAny>, budget: &BudgetConfig) -> PyResult<ParsedItem> {
    if let Ok(expr) = obj.extract::<PyRef<'_, PyMathExpr>>() {
        return Ok(ParsedItem::Expr(expr.inner.clone()));
    }
    if obj.is_instance_of::<PyBool>() {
        // Consistent boolean handling across `verify()` and `MathExpr.__eq__`: never coerce `True` to `1`
        return Ok(ParsedItem::Str(obj.str()?.to_string()));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(ParsedItem::Str(s));
    }
    if obj.is_instance_of::<PyInt>() {
        let bi = py_int_to_bigint(obj, budget.max_bigint_bits)?;
        return Ok(ParsedItem::Expr(Expr::Int(bi)));
    }
    if obj.is_instance_of::<pyo3::types::PyFloat>() {
        if let Ok(f) = obj.extract::<f64>() {
            return Ok(ParsedItem::Expr(Expr::Float(f, format!("{}", f))));
        }
    }
    // External exact objects (e.g. SymPy / Fraction / Decimal): parse `str(obj)` before lossy `f64`!
    let s = obj.str()?.to_string();
    if let Ok(e) = crate::parser::parse_plain_expr(&s, budget) {
        return Ok(ParsedItem::Expr(crate::simplify::simplify_basic(e, budget)));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(ParsedItem::Expr(Expr::Float(f, format!("{}", f))));
    }
    Ok(ParsedItem::Str(s))
}

fn timeout_to_deadline(timeout: Option<i64>) -> PyResult<Result<Option<Instant>, ()>> {
    const MAX_TIMEOUT_SECS: i64 = 3_153_600_000; // 100 years — consistent across Linux/macOS/Windows
    match timeout {
        None => Ok(Ok(None)),
        Some(secs) if secs <= 0 => Ok(Err(())),
        Some(secs) if secs > MAX_TIMEOUT_SECS => Err(PyValueError::new_err(
            "timeout value exceeds maximum supported duration",
        )),
        Some(secs) => match Instant::now().checked_add(Duration::from_secs(secs as u64)) {
            Some(dl) => Ok(Ok(Some(dl))),
            None => Err(PyValueError::new_err(
                "timeout value exceeds representable Instant range",
            )),
        },
    }
}

/// Drop-in replacement for `math_verify.parse(...)`.
/// 100% thread-safe, releases the GIL, and enforces strict node/depth/token safety budgets.
#[pyfunction]
#[pyo3(signature = (
    pred,
    extraction_config = None,
    fallback_mode = "first_match",
    extraction_mode = "any_match",
    parsing_timeout = Some(5),
    raise_on_error = false
))]
fn parse(
    py: Python<'_>,
    pred: &str,
    extraction_config: Option<&Bound<'_, PyAny>>,
    fallback_mode: &str,
    extraction_mode: &str,
    parsing_timeout: Option<i64>,
    raise_on_error: bool,
) -> PyResult<Vec<PyObject>> {
    let deadline = match timeout_to_deadline(parsing_timeout)? {
        Ok(dl) => dl,
        Err(()) => {
            if raise_on_error {
                return Err(TimeoutException::new_err("parsing timed out"));
            }
            return Ok(Vec::new());
        }
    };
    let targets = extract_targets(extraction_config)?;
    let fb = parse_fallback_mode(fallback_mode)?;
    let em = parse_extraction_mode(extraction_mode)?;
    let budget = BudgetConfig::default();

    let items = match py.allow_threads(|| {
        crate::extractor::extract_and_parse_with_deadline(pred, &targets, fb, em, &budget, deadline)
    }) {
        Ok(v) => v,
        Err(()) => {
            if raise_on_error {
                return Err(TimeoutException::new_err("parsing timed out"));
            }
            return Ok(Vec::new());
        }
    };
    if let Some(dl) = deadline {
        if Instant::now() >= dl {
            if raise_on_error {
                return Err(TimeoutException::new_err("parsing timed out"));
            }
            return Ok(Vec::new());
        }
    }

    let mut py_out = Vec::with_capacity(items.len());
    for item in items {
        py_out.push(parsed_item_to_py(py, item)?);
    }
    Ok(py_out)
}

/// Drop-in replacement for `math_verify.verify(...)`.
/// 100% thread-safe, releases the GIL, and enforces strict safety budgets.
#[pyfunction]
#[pyo3(signature = (
    gold,
    target,
    float_rounding = 6,
    numeric_precision = 15,
    strict = true,
    allow_set_relation_comp = false,
    timeout_seconds = Some(5),
    raise_on_error = false
))]
#[allow(clippy::too_many_arguments)]
fn verify(
    py: Python<'_>,
    gold: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    float_rounding: i32,
    numeric_precision: usize,
    strict: bool,
    allow_set_relation_comp: bool,
    timeout_seconds: Option<i64>,
    raise_on_error: bool,
) -> PyResult<bool> {
    let deadline = match timeout_to_deadline(timeout_seconds)? {
        Ok(dl) => dl,
        Err(()) => {
            if raise_on_error {
                return Err(TimeoutException::new_err("verification timed out"));
            }
            return Ok(false);
        }
    };
    let cfg = VerifyConfig {
        float_rounding,
        numeric_precision,
        strict,
        allow_set_relation_comp,
        budget: BudgetConfig::default(),
        deadline,
    };

    let gold_items = py_to_parsed_items(gold, &cfg.budget)?;
    let target_items = py_to_parsed_items(target, &cfg.budget)?;

    match py.allow_threads(|| verify_items_checked(&gold_items, &target_items, &cfg)) {
        Ok(res) => Ok(res),
        Err(()) => {
            if raise_on_error {
                Err(TimeoutException::new_err("verification timed out"))
            } else {
                Ok(false)
            }
        }
    }
}

/// High-throughput, GIL-free, Rayon-parallel batch `verify()` across pre-parsed gold/target pairs.
#[pyfunction]
#[pyo3(signature = (
    golds,
    targets,
    float_rounding = 6,
    numeric_precision = 15,
    strict = true,
    allow_set_relation_comp = false
))]
#[allow(clippy::too_many_arguments)]
fn verify_batch(
    py: Python<'_>,
    golds: &Bound<'_, PyList>,
    targets: &Bound<'_, PyList>,
    float_rounding: i32,
    numeric_precision: usize,
    strict: bool,
    allow_set_relation_comp: bool,
) -> PyResult<Vec<bool>> {
    if golds.len() != targets.len() {
        return Err(PyValueError::new_err(format!(
            "golds (len {}) and targets (len {}) must have the same length",
            golds.len(),
            targets.len()
        )));
    }
    let cfg = VerifyConfig {
        float_rounding,
        numeric_precision,
        strict,
        allow_set_relation_comp,
        budget: BudgetConfig::default(),
        deadline: None,
    };
    let gold_snapshot: Vec<Bound<'_, PyAny>> = golds.iter().collect();
    let target_snapshot: Vec<Bound<'_, PyAny>> = targets.iter().collect();
    let mut gold_rows = Vec::with_capacity(gold_snapshot.len());
    let mut target_rows = Vec::with_capacity(target_snapshot.len());
    for g in &gold_snapshot {
        gold_rows.push(py_to_parsed_items(g, &cfg.budget)?);
    }
    for t in &target_snapshot {
        target_rows.push(py_to_parsed_items(t, &cfg.budget)?);
    }
    if gold_rows.len() != target_rows.len() {
        return Err(PyValueError::new_err(
            "golds and targets length changed during conversion",
        ));
    }
    Ok(py.allow_threads(|| {
        gold_rows
            .par_iter()
            .zip(target_rows.par_iter())
            .map(|(g, t)| verify_items(g, t, &cfg))
            .collect()
    }))
}

/// Pack a Python iterable of strings into a single contiguous UTF-8 arena + `(start, end)` spans.
/// Rejects bare `str` inputs and checks capacity overflow safely (zero `unsafe`).
fn pack_str_arena(seq: &Bound<'_, PyAny>) -> PyResult<(String, Vec<(usize, usize)>)> {
    if seq.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "expected a sequence of strings, not a bare str",
        ));
    }
    if let Ok(list) = seq.downcast::<PyList>() {
        let n = list.len();
        let mut total_bytes = 0usize;
        for item in list.iter() {
            let s = item.downcast::<PyString>()?;
            total_bytes = total_bytes
                .checked_add(s.to_str()?.len())
                .ok_or_else(|| PyValueError::new_err("batch string arena exceeds size limit"))?;
        }
        let mut arena = String::new();
        arena
            .try_reserve(total_bytes)
            .map_err(|_| PyValueError::new_err("batch string arena allocation failed"))?;
        let mut spans = Vec::with_capacity(n);
        for item in list.iter() {
            let s = item.downcast::<PyString>()?;
            let slice = s.to_str()?;
            let start = arena.len();
            arena.push_str(slice);
            spans.push((start, arena.len()));
        }
        return Ok((arena, spans));
    }
    let mut arena = String::new();
    let mut spans = Vec::new();
    for item in seq.try_iter()? {
        let item = item?;
        let s = item.downcast::<PyString>()?;
        let slice = s.to_str()?;
        arena
            .try_reserve(slice.len())
            .map_err(|_| PyValueError::new_err("batch string arena allocation failed"))?;
        let start = arena.len();
        arena.push_str(slice);
        spans.push((start, arena.len()));
    }
    Ok((arena, spans))
}

/// High-throughput, GIL-free, Rayon-parallel batch parse + verify for RLVR rollouts.
/// Takes equal-length sequences of raw gold strings and model prediction strings, returns `list[bool]`.
#[pyfunction]
#[pyo3(signature = (
    golds,
    preds,
    extraction_config = None,
    fallback_mode = "first_match",
    extraction_mode = "any_match",
    float_rounding = 6,
    numeric_precision = 15,
    strict = true,
    allow_set_relation_comp = false
))]
#[allow(clippy::too_many_arguments)]
fn parse_and_verify_batch(
    py: Python<'_>,
    golds: &Bound<'_, PyAny>,
    preds: &Bound<'_, PyAny>,
    extraction_config: Option<&Bound<'_, PyAny>>,
    fallback_mode: &str,
    extraction_mode: &str,
    float_rounding: i32,
    numeric_precision: usize,
    strict: bool,
    allow_set_relation_comp: bool,
) -> PyResult<Vec<bool>> {
    let (g_arena, g_spans) = pack_str_arena(golds)?;
    let (p_arena, p_spans) = pack_str_arena(preds)?;
    if g_spans.len() != p_spans.len() {
        return Err(PyValueError::new_err(format!(
            "golds (len {}) and preds (len {}) must have the same length",
            g_spans.len(),
            p_spans.len()
        )));
    }
    let targets = extract_targets(extraction_config)?;
    let fb = parse_fallback_mode(fallback_mode)?;
    let em = parse_extraction_mode(extraction_mode)?;
    let cfg = VerifyConfig {
        float_rounding,
        numeric_precision,
        strict,
        allow_set_relation_comp,
        budget: BudgetConfig::default(),
        deadline: None,
    };

    let results = py.allow_threads(|| {
        g_spans
            .par_iter()
            .zip(p_spans.par_iter())
            .map(|(&(gs, ge), &(ps, pe))| {
                let g = &g_arena[gs..ge];
                let p = &p_arena[ps..pe];
                let gp = extract_and_parse(g, &targets, fb, em, &cfg.budget);
                let pp = extract_and_parse(p, &targets, fb, em, &cfg.budget);
                verify_items(&gp, &pp, &cfg)
            })
            .collect()
    });
    Ok(results)
}

/// High-throughput, GIL-free batch `parse()` across a sequence of model outputs.
#[pyfunction]
#[pyo3(signature = (
    preds,
    extraction_config = None,
    fallback_mode = "first_match",
    extraction_mode = "any_match"
))]
fn parse_batch(
    py: Python<'_>,
    preds: &Bound<'_, PyAny>,
    extraction_config: Option<&Bound<'_, PyAny>>,
    fallback_mode: &str,
    extraction_mode: &str,
) -> PyResult<Vec<Vec<PyObject>>> {
    let (p_arena, p_spans) = pack_str_arena(preds)?;
    let targets = extract_targets(extraction_config)?;
    let fb = parse_fallback_mode(fallback_mode)?;
    let em = parse_extraction_mode(extraction_mode)?;
    let budget = BudgetConfig::default();

    let parsed: Vec<Vec<ParsedItem>> = py.allow_threads(|| {
        p_spans
            .par_iter()
            .map(|&(ps, pe)| extract_and_parse(&p_arena[ps..pe], &targets, fb, em, &budget))
            .collect()
    });

    let mut out = Vec::with_capacity(parsed.len());
    for row in parsed {
        let mut py_row = Vec::with_capacity(row.len());
        for item in row {
            py_row.push(parsed_item_to_py(py, item)?);
        }
        out.push(py_row);
    }
    Ok(out)
}

pub fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("TimeoutException", m.py().get_type::<TimeoutException>())?;
    m.add_class::<PyMathExpr>()?;
    m.add_class::<PyNormalizationConfig>()?;
    m.add_class::<PyLatexExtractionConfig>()?;
    m.add_class::<PyExprExtractionConfig>()?;
    m.add_class::<PyStringExtractionConfig>()?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    m.add_function(wrap_pyfunction!(verify, m)?)?;
    m.add_function(wrap_pyfunction!(verify_batch, m)?)?;
    m.add_function(wrap_pyfunction!(parse_batch, m)?)?;
    m.add_function(wrap_pyfunction!(parse_and_verify_batch, m)?)?;
    Ok(())
}
