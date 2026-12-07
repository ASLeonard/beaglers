//! Core data structures and configuration for `beaglers`.

pub mod config;
pub mod genmap;
pub mod gl;
pub mod gt;
pub mod heap;
pub mod marker;
pub mod profiler;
pub mod rng;
pub mod sample;
pub mod simd;
pub mod window;

pub use config::{BedMultiallelic, Config, DEFAULT_SAMPLE_CHUNK, OutFormat, Par};
pub use genmap::{GeneticMap, MarkerMap, PlinkGenMap, PositionMap, Steps};
pub use gl::{GlMatrix, GlMatrixBuilder, MaskedEndsGL, PL_TO_LIKE_LUT, genotype_index};
pub use gt::{
    BiallelicRowBuilder, BitArray, CarrierList, HaplotypeMatrix, RefPanel, RefRecord, TargetGT,
    TargetRow,
};
pub use heap::JavaMinHeap;
pub use marker::{ChromIds, ChromInterval, MarkerTable, bits_per_allele, n_genotypes};
pub use rng::{BeagleRng, JavaRng};
pub use sample::{NuclearFamilies, Pedigree, SampleTable};
pub use window::{MarkerIndices, Window};
