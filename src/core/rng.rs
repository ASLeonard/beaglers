//! Deterministic native RNG wrapping `fastrand::Rng`.

/// Pipeline RNG backed by `fastrand::Rng`.
#[derive(Debug, Clone)]
#[repr(transparent)]
pub struct BeagleRng(fastrand::Rng);

impl BeagleRng {
    #[inline]
    pub fn new(seed: i64) -> Self {
        Self(fastrand::Rng::with_seed(seed as u64))
    }

    #[inline]
    pub fn next_int(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive, got {bound}");
        self.0.i32(0..bound)
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "bound must be positive, got {bound}");
        self.0.usize(0..bound)
    }

    #[inline]
    pub fn next_long(&mut self) -> i64 {
        self.0.i64(..)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0.u64(..)
    }

    #[inline]
    pub fn next_float(&mut self) -> f32 {
        self.0.f32()
    }

    #[inline]
    pub fn next_double(&mut self) -> f64 {
        self.0.f64()
    }

    #[inline]
    pub fn next_bool(&mut self) -> bool {
        self.0.bool()
    }

    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        self.shuffle_prefix(slice, slice.len());
    }

    /// Partial Fisher-Yates shuffle placing `n_elements` randomly chosen elements
    /// at the front of `slice`.
    pub fn shuffle_prefix<T>(&mut self, slice: &mut [T], n_elements: usize) {
        assert!(
            n_elements <= slice.len(),
            "n_elements ({n_elements}) > slice.len() ({})",
            slice.len()
        );
        let len = slice.len();
        for j in 0..n_elements {
            let k = self.0.usize(j..len);
            slice.swap(j, k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beagle_rng_is_deterministic_and_bounded() {
        let mut r1 = BeagleRng::new(42);
        let mut r2 = BeagleRng::new(42);
        for _ in 0..64 {
            let bound = 13usize;
            let a = r1.next_usize(bound);
            let b = r2.next_usize(bound);
            assert_eq!(a, b);
            assert!(a < bound);
            let x = r1.next_int(7);
            let y = r2.next_int(7);
            assert_eq!(x, y);
            assert!((0..7).contains(&x));
            let f1 = r1.next_float();
            let f2 = r2.next_float();
            assert_eq!(f1, f2);
            assert!((0.0..1.0).contains(&f1));
        }

        let mut s1 = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut s2 = s1;
        r1.shuffle_prefix(&mut s1, 4);
        r2.shuffle_prefix(&mut s2, 4);
        assert_eq!(s1, s2);

        let mut z = [10, 20, 30];
        r1.shuffle_prefix(&mut z, 0);
        assert_eq!(z, [10, 20, 30]);
    }
}
