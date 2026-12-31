//! Core data structures and configuration for `beaglers`.

pub mod config;
pub mod genmap;
pub mod gl;
pub mod gt;
pub mod marker;
pub mod profiler;
pub mod rng;
pub mod sample;
pub mod simd;
pub mod window;

pub use config::{
    BedMultiallelic, Config, DEFAULT_SAMPLE_CHUNK, ImpIbsMode, OutFormat, auto_imp_state_mem_gb,
};
pub use genmap::{GeneticMap, MarkerMap, PlinkGenMap, PositionMap, Steps};
pub use gl::{GlMatrix, GlMatrixBuilder, PL_TO_LIKE_LUT, genotype_index};
pub use gt::{
    BiallelicRowBuilder, BitArray, CarrierList, HaplotypeMatrix, RefPanel, RefRecord, TargetGT,
    TargetRow,
};
pub use marker::{
    ChromIds, ChromInterval, FemalePloidy, HaploidMarkerMasks, HaploidRegionProps, HaploidRegions,
    MarkerTable, NamedChromInterval, bits_per_allele, n_genotypes,
};
pub use rng::{device_seed, shuffle_prefix};
pub use sample::{Pedigree, SampleSex, SampleTable};
pub use window::{MarkerIndices, Window};

/// Canonical missing `f32` sentinel matching BCF missing float bits (`0x7F80_0001`).
pub const MISSING_F32: f32 = f32::from_bits(0x7F80_0001);
