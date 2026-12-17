//! Entropy estimates used to choose transform parameters.

/// Total weight of the prior counts of [`SymbolCosts`], in symbols.
const PRIOR_WEIGHT: f32 = 16.0;

/// Estimated cost in bits of each value of one channel, from the values
/// accumulated over the blocks whose transform parameters are already chosen.
///
/// The cost of a value is minus the base-2 logarithm of its frequency: values
/// that are already common are cheap, which makes blocks agree on similar
/// values, as an entropy coder rewards. The counts start from a small prior
/// that favors values close to zero in two's complement, so that the first
/// blocks prefer small residuals.
pub(super) struct SymbolCosts {
    counts: [f32; 256],
    total: f32,
    /// Base-2 logarithm of `total`.
    log_total: f32,
    /// Base-2 logarithm of each count.
    log_counts: [f32; 256],
    /// Whether each count changed since the last update.
    changed: [bool; 256],
    /// The values whose count changed since the last update.
    changed_values: Vec<u8>,
}

impl SymbolCosts {
    pub(super) fn new() -> Self {
        let weight = |value: usize| 1.0 / (1.0 + f32::from((value as u8 as i8).unsigned_abs()));
        let sum: f32 = (0..256).map(weight).sum();
        let mut costs = Self {
            counts: std::array::from_fn(|value| PRIOR_WEIGHT * weight(value) / sum),
            total: PRIOR_WEIGHT,
            log_total: 0.0,
            log_counts: [0.0; 256],
            changed: [false; 256],
            changed_values: (0..=255).collect(),
        };
        costs.update();
        costs
    }

    /// Estimated cost of `value`, in bits.
    #[inline(always)]
    pub(super) fn bits(&self, value: u8) -> f32 {
        self.log_total - self.log_counts[usize::from(value)]
    }

    /// Estimated cost of `value`, in bits, minus a constant: the base-2
    /// logarithm of the total count. Enough to compare sets of values of
    /// equal size.
    #[inline(always)]
    pub(super) fn relative_bits(&self, value: u8) -> f32 {
        -self.log_counts[usize::from(value)]
    }

    /// Adds `values` to the counts; call [`Self::update`] to refresh the costs.
    pub(super) fn add(&mut self, values: impl Iterator<Item = u8>) {
        for value in values {
            let index = usize::from(value);
            self.counts[index] += 1.0;
            self.total += 1.0;
            if !self.changed[index] {
                self.changed[index] = true;
                self.changed_values.push(value);
            }
        }
    }

    /// Recomputes the costs from the counts.
    pub(super) fn update(&mut self) {
        self.log_total = self.total.log2();
        for value in self.changed_values.drain(..) {
            let index = usize::from(value);
            self.log_counts[index] = self.counts[index].log2();
            self.changed[index] = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prior_prefers_small_values() {
        let costs = SymbolCosts::new();
        assert!(costs.bits(0) < costs.bits(1));
        assert_eq!(costs.bits(1), costs.bits(255));
        assert!(costs.bits(1) < costs.bits(100));
        assert_eq!(costs.bits(127), costs.bits(129));
    }

    #[test]
    fn common_values_become_cheap() {
        let mut costs = SymbolCosts::new();
        costs.add(std::iter::repeat(77).take(1000));
        costs.add(std::iter::repeat(3).take(1000));
        costs.update();
        // Two equally common values cost about one bit each.
        assert!((costs.bits(77) - 1.0).abs() < 0.05);
        assert!((costs.bits(3) - 1.0).abs() < 0.05);
        assert!(costs.bits(0) > 8.0);
    }
}
