//! Deterministic RNG matching `java.util.Random` 48-bit LCG and
//! `beagle5/blbutil/Utilities.java:shuffle` semantics.

const MULTIPLIER: u64 = 0x5DEECE66D;
const ADDEND: u64 = 0xB;
const MASK: u64 = (1u64 << 48) - 1;
const DOUBLE_UNIT: f64 = 1.0 / ((1u64 << 53) as f64);
const FLOAT_UNIT: f32 = 1.0 / ((1u32 << 24) as f32);

/// Exact Rust implementation of `java.util.Random` (48-bit LCG).
#[derive(Debug, Clone)]
pub struct JavaRng {
    seed: u64,
}

impl JavaRng {
    /// Creates a new `JavaRng` initialized with `seed` using Java's
    /// `initialScramble`: `(seed ^ 0x5DEECE66DL) & ((1L << 48) - 1)`.
    #[inline]
    pub fn new(seed: i64) -> Self {
        Self {
            seed: ((seed as u64) ^ MULTIPLIER) & MASK,
        }
    }

    /// Re-seeds the generator using Java's `setSeed`.
    #[inline]
    pub fn set_seed(&mut self, seed: i64) {
        self.seed = ((seed as u64) ^ MULTIPLIER) & MASK;
    }

    /// Generates the next pseudorandom number with `bits` low-order bits
    /// (1 <= bits <= 32), matching `java.util.Random.next(int bits)`.
    #[inline]
    pub fn next(&mut self, bits: u32) -> u32 {
        debug_assert!((1..=32).contains(&bits));
        self.seed = (self.seed.wrapping_mul(MULTIPLIER).wrapping_add(ADDEND)) & MASK;
        (self.seed >> (48 - bits)) as u32
    }

    /// Returns the next pseudorandom `i32` (32 bits), matching `Random.nextInt()`.
    #[inline]
    pub fn next_i32(&mut self) -> i32 {
        self.next(32) as i32
    }

    /// Returns a pseudorandom `i32` uniformly distributed in `[0, bound)`,
    /// matching `java.util.Random.nextInt(int bound)`.
    ///
    /// # Panics
    /// Panics if `bound <= 0`.
    #[inline]
    pub fn next_int(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive, got {bound}");
        let r = self.next(31) as i32;
        let m = bound - 1;
        if (bound & m) == 0 {
            (((bound as i64) * (r as i64)) >> 31) as i32
        } else {
            let mut u = r;
            loop {
                let rem = u % bound;
                if u.wrapping_sub(rem).wrapping_add(m) >= 0 {
                    return rem;
                }
                u = self.next(31) as i32;
            }
        }
    }

    /// Returns the next pseudorandom `i64`, matching `java.util.Random.nextLong()`.
    #[inline]
    pub fn next_long(&mut self) -> i64 {
        let hi = self.next(32) as i32 as i64;
        let lo = self.next(32) as i32 as i64;
        (hi << 32).wrapping_add(lo)
    }

    /// Returns the next pseudorandom `f32` in `[0.0, 1.0)`, matching `Random.nextFloat()`.
    #[inline]
    pub fn next_float(&mut self) -> f32 {
        (self.next(24) as f32) * FLOAT_UNIT
    }

    /// Returns the next pseudorandom `f64` in `[0.0, 1.0)`, matching `Random.nextDouble()`.
    #[inline]
    pub fn next_double(&mut self) -> f64 {
        let hi = self.next(26) as u64;
        let lo = self.next(27) as u64;
        (((hi << 27) + lo) as f64) * DOUBLE_UNIT
    }

    /// Returns the next pseudorandom `bool`, matching `Random.nextBoolean()`.
    #[inline]
    pub fn next_bool(&mut self) -> bool {
        self.next(1) != 0
    }

    /// Fisher-Yates shuffle matching `beagle5/blbutil/Utilities.java:shuffle(int[], Random)`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        self.shuffle_prefix(slice, slice.len());
    }

    /// Partial Fisher-Yates shuffle placing `n_elements` randomly chosen elements
    /// at the front of `slice`, matching `beagle5/blbutil/Utilities.java:shuffle(int[], int, Random)`.
    ///
    /// Leaves `slice` unchanged if `n_elements == 0`.
    ///
    /// # Panics
    /// Panics if `n_elements > slice.len()`.
    pub fn shuffle_prefix<T>(&mut self, slice: &mut [T], n_elements: usize) {
        assert!(
            n_elements <= slice.len(),
            "n_elements ({n_elements}) > slice.len() ({})",
            slice.len()
        );
        let len = slice.len();
        for j in 0..n_elements {
            let x = self.next_int((len - j) as i32) as usize;
            slice.swap(j, j + x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn java_rng_known_sequence_seed_minus_99999() {
        // Exact values verified against OpenJDK java.util.Random(-99999L)
        let mut rng = JavaRng::new(-99999);
        assert_eq!(rng.next_i32(), 1971967714);
        assert_eq!(rng.next_int(100), 71);
        assert_eq!(rng.next_int(64), 60);
        assert_eq!(rng.next_long(), -5890575178875081199);
        assert!((rng.next_float() - 0.47970104f32).abs() < 1e-7);
        assert!((rng.next_double() - 0.4121266216017232f64).abs() < 1e-15);

        let mut arr = [0, 1, 2, 3, 4, 5, 6, 7];
        rng.shuffle_prefix(&mut arr, 4);
        assert_eq!(arr, [6, 1, 4, 0, 2, 5, 3, 7]);
    }

    #[test]
    fn java_rng_seed_zero_reference_values() {
        // Exact values verified against OpenJDK java.util.Random(0L)
        let mut rng = JavaRng::new(0);
        assert_eq!(rng.next_i32(), -1155484576);
        assert_eq!(rng.next_i32(), -723955400);
        assert_eq!(rng.next_int(100), 29);
        assert_eq!(rng.next_int(64), 38);
        assert_eq!(rng.next_long(), -6688467811848818630);
        assert!((rng.next_float() - 0.550437f32).abs() < 1e-7);
        assert!((rng.next_double() - 0.11700660880722513f64).abs() < 1e-15);
    }

    #[test]
    fn shuffle_prefix_matches_utilities_shuffle() {
        let mut rng = JavaRng::new(42);
        let mut a = [0, 1, 2, 3, 4, 5, 6, 7];
        rng.shuffle_prefix(&mut a, 3);

        let mut rng2 = JavaRng::new(42);
        let mut b = [0, 1, 2, 3, 4, 5, 6, 7];
        for j in 0..3 {
            let x = rng2.next_int((8 - j) as i32) as usize;
            b.swap(j, j + x);
        }
        assert_eq!(a, b);
    }

    #[test]
    fn shuffle_prefix_zero_leaves_unchanged() {
        let mut rng = JavaRng::new(1);
        let mut a = [10, 20, 30];
        rng.shuffle_prefix(&mut a, 0);
        assert_eq!(a, [10, 20, 30]);
    }
}
