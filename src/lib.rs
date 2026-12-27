pub mod config;
pub mod ast;
pub mod normalizer;
pub mod extractor;
pub mod lexer;
pub mod parser;
pub mod numeric;
pub mod simplify;
pub mod verifier;
pub mod pybindings;

#[cfg(test)]
mod tests;

use pyo3::prelude::*;

#[pymodule]
fn _math_verify_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    pybindings::register_module(m)
}
