//! Exact `java.util.PriorityQueue` binary min-heap matching OpenJDK's sift-up
//! and sift-down tie-breaking semantics.

/// Array-backed binary min-heap matching `java.util.PriorityQueue`.
///
/// Unlike `std::collections::BinaryHeap`, `JavaMinHeap` uses `sift_up` breaking
/// on `x >= queue[parent]` and `sift_down` picking the right child only when
/// `queue[child] > queue[right]` and breaking on `x <= queue[child]`, preserving
/// exact Java tie-breaking and heap layout when keys are equal.
#[derive(Debug, Clone)]
pub struct JavaMinHeap<T: Ord> {
    queue: Vec<T>,
}

impl<T: Ord> Default for JavaMinHeap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Ord> JavaMinHeap<T> {
    /// Creates an empty `JavaMinHeap`.
    #[inline]
    pub fn new() -> Self {
        Self { queue: Vec::new() }
    }

    /// Creates an empty `JavaMinHeap` with preallocated capacity.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            queue: Vec::with_capacity(capacity),
        }
    }

    /// Returns the number of elements in the heap.
    #[inline]
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Returns `true` if the heap contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Removes all elements from the heap.
    #[inline]
    pub fn clear(&mut self) {
        self.queue.clear();
    }

    /// Returns a reference to the minimum element without removing it.
    #[inline]
    pub fn peek(&self) -> Option<&T> {
        self.queue.first()
    }

    /// Inserts an element using `java.util.PriorityQueue::offer` (`siftUpComparable`).
    #[inline]
    pub fn offer(&mut self, x: T) {
        let mut k = self.queue.len();
        self.queue.push(x);
        while k > 0 {
            let parent = (k - 1) >> 1;
            if self.queue[k] >= self.queue[parent] {
                break;
            }
            self.queue.swap(k, parent);
            k = parent;
        }
    }

    /// Removes and returns the minimum element using `java.util.PriorityQueue::poll` (`siftDownComparable`).
    #[inline]
    pub fn poll(&mut self) -> Option<T> {
        if self.queue.is_empty() {
            return None;
        }
        let res = self.queue.swap_remove(0);
        let n = self.queue.len();
        if n > 0 {
            let half = n >> 1;
            let mut k = 0usize;
            while k < half {
                let mut child = (k << 1) + 1;
                let right = child + 1;
                if right < n && self.queue[child] > self.queue[right] {
                    child = right;
                }
                if self.queue[k] <= self.queue[child] {
                    break;
                }
                self.queue.swap(k, child);
                k = child;
            }
        }
        Some(res)
    }
}

#[cfg(test)]
mod tests {
    use super::JavaMinHeap;
    use std::cmp::Ordering;

    #[derive(Debug, Clone, Copy, Eq, PartialEq)]
    struct Item {
        key: usize,
        id: usize,
    }

    impl Ord for Item {
        fn cmp(&self, other: &Self) -> Ordering {
            self.key.cmp(&other.key)
        }
    }

    impl PartialOrd for Item {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    #[test]
    fn min_heap_orders_and_preserves_java_tie_breaking() {
        let mut h = JavaMinHeap::with_capacity(8);
        assert!(h.is_empty());
        assert_eq!(h.peek(), None);
        assert_eq!(h.poll(), None);

        for id in 0..5 {
            h.offer(Item { key: 10, id });
        }
        assert_eq!(h.len(), 5);
        assert_eq!(h.peek().unwrap().id, 0);

        // Offer smaller element: sifts to root, pushing id=0 down to child
        h.offer(Item { key: 5, id: 99 });
        assert_eq!(h.poll().unwrap(), Item { key: 5, id: 99 });

        // After polling root (key=5), last element (id=0 moved to index 2, then swapped? Wait:
        // Trace OpenJDK:
        // Initial [10@0, 10@1, 10@2, 10@3, 10@4]
        // offer(5@99) at k=5 -> parent=2 (10@2 > 5@99) -> swap -> [10@0, 10@1, 5@99, 10@3, 10@4, 10@2]
        // k=2 -> parent=0 (10@0 > 5@99) -> swap -> [5@99, 10@1, 10@0, 10@3, 10@4, 10@2]
        // poll() -> pop 5@99, x=10@2 at k=0, n=5, half=2:
        //   child=1 (10@1), right=2 (10@0), 10@1 > 10@0 is false -> child=1
        //   10@2 <= 10@1 is true -> break!
        // Next poll removes 10@2, moves last element 10@4 to root, then 10@3, 10@0, 10@1
        let mut polled = Vec::new();
        while let Some(it) = h.poll() {
            polled.push(it.id);
        }
        assert_eq!(polled, vec![2, 4, 3, 0, 1]);
    }
}
