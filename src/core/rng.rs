//! RNG helper utilities backed by `fastrand::Rng` and OS device entropy.

/// Returns a random 64-bit seed drawn from OS/device entropy (`/dev/urandom` on Unix),
/// falling back to `fastrand::u64(..)` if unavailable.
pub fn device_seed() -> u64 {
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let mut buf = [0u8; 8];
            if f.read_exact(&mut buf).is_ok() {
                return u64::from_ne_bytes(buf);
            }
        }
    }
    fastrand::u64(..)
}

/// Partial Fisher-Yates shuffle placing `n_elements` randomly chosen elements
/// at the front of `slice`.
pub fn shuffle_prefix<T>(rng: &mut fastrand::Rng, slice: &mut [T], n_elements: usize) {
    assert!(
        n_elements <= slice.len(),
        "n_elements ({n_elements}) > slice.len() ({})",
        slice.len()
    );
    let len = slice.len();
    for j in 0..n_elements {
        let k = rng.usize(j..len);
        slice.swap(j, k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_seed_draws_non_constant_entropy() {
        let seeds: Vec<u64> = (0..8).map(|_| device_seed()).collect();
        assert!(seeds.windows(2).any(|w| w[0] != w[1]));
    }

    #[test]
    fn shuffle_prefix_is_deterministic_and_preserves_elements() {
        let mut r1 = fastrand::Rng::with_seed(12345);
        let mut r2 = fastrand::Rng::with_seed(12345);

        let mut s1 = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut s2 = s1;
        shuffle_prefix(&mut r1, &mut s1, 4);
        shuffle_prefix(&mut r2, &mut s2, 4);
        assert_eq!(s1, s2);
        let mut sorted = s1;
        sorted.sort_unstable();
        assert_eq!(sorted, [0, 1, 2, 3, 4, 5, 6, 7]);

        let mut z = [10, 20, 30];
        shuffle_prefix(&mut r1, &mut z, 0);
        assert_eq!(z, [10, 20, 30]);
    }
}
