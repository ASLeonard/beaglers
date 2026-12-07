//! High-throughput Rust genotype phasing, GL calling, and imputation engine.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod cli;
pub mod core;
pub mod gl;
pub mod imp;
pub mod io;
pub mod phase;
