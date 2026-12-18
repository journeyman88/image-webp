//! Meta prefix codes: the image is split into square blocks, and each block
//! codes its symbols with one of several groups of prefix codes, so that
//! regions with different statistics get codes of their own. The group of each
//! block is stored in a subsampled image, the entropy image.
//!
//! The groups come from clustering the histograms of the blocks: clusters are
//! merged while the estimated size of the image shrinks, then each block moves
//! to the group that codes its symbols in the fewest bits.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::OnceLock;

use super::backward_refs::BackwardRefs;
use super::color_cache::{for_each_symbol, Symbol};
use super::Histogram;

/// Smallest block size of the entropy image, in bits, that the format allows.
const MIN_BLOCK_BITS: u8 = 2;
/// Largest block size of the entropy image, in bits, that the format allows.
const MAX_BLOCK_BITS: u8 = 9;
/// The entropy image stores group indices in 16 bits.
const MAX_GROUPS: usize = 1 << 16;

/// Number of ranges each of the three features of the entropy binning is
/// split into.
const BINS_PER_FEATURE: usize = 4;
/// Largest number of clusters whose every pair is compared before merging;
/// above it, pairs are sampled.
const MAX_GREEDY_CLUSTERS: usize = 64;
/// Number of pairs sampled for each merge above [`MAX_GREEDY_CLUSTERS`].
const SAMPLED_PAIRS: usize = 32;

/// Settings of the search for meta prefix codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MetaPrefixParams {
    /// Block size of the entropy image, in bits; raised for large images
    /// until they have at most `max_blocks` blocks.
    pub(super) block_bits: u8,
    /// Largest number of blocks whose histograms are clustered, which bounds
    /// the memory and the time of the clustering.
    pub(super) max_blocks: usize,
    /// Number of times the groups are merged again after the blocks moved to
    /// their best group, and the blocks moved again.
    pub(super) refinements: usize,
    /// Largest number of groups of prefix codes.
    pub(super) max_groups: usize,
}

/// Calls `f` with the column, the row and the value of each symbol of `refs`,
/// coded with a color cache of `cache_bits` bits, in stream order. A backward
/// reference is placed at the first pixel it copies to, where the decoder
/// picks its prefix codes.
#[inline(always)]
pub(super) fn for_each_placed_symbol<E>(
    refs: &BackwardRefs,
    argb: &[u32],
    width: usize,
    cache_bits: u8,
    mut f: impl FnMut(usize, usize, Symbol) -> Result<(), E>,
) -> Result<(), E> {
    let (mut x, mut y) = (0, 0);
    for_each_symbol(refs, argb, cache_bits, |symbol| {
        f(x, y, symbol)?;
        x += match symbol {
            Symbol::Copy(backward_ref) => usize::from(backward_ref.len),
            Symbol::Literal(_) | Symbol::CacheIndex(_) => 1,
        };
        if x >= width {
            y += x / width;
            x %= width;
        }
        Ok(())
    })
}

/// The groups of prefix codes of an image and the group of each block.
pub(super) struct Clusters {
    /// Block size, in bits.
    pub(super) bits: u8,
    /// Number of blocks in a row of the image.
    pub(super) blocks_x: usize,
    /// Group of each block, in raster order.
    pub(super) block_groups: Vec<u16>,
    /// Histogram of the symbols of each group.
    pub(super) histograms: Vec<Histogram>,
}

/// Number of blocks of `1 << bits` pixels needed to cover `size` pixels.
fn blocks(size: usize, bits: u8) -> usize {
    size.div_ceil(1 << bits)
}

/// Splits the image into blocks and clusters the histograms of their symbols,
/// coded with a color cache of `cache_bits` bits, into at most
/// `params.max_groups` groups.
pub(super) fn cluster_histograms(
    refs: &BackwardRefs,
    argb: &[u32],
    width: usize,
    cache_bits: u8,
    params: MetaPrefixParams,
) -> Clusters {
    let height = argb.len() / width;
    let mut bits = params.block_bits.clamp(MIN_BLOCK_BITS, MAX_BLOCK_BITS);
    while bits < MAX_BLOCK_BITS && blocks(width, bits) * blocks(height, bits) > params.max_blocks {
        bits += 1;
    }
    let blocks_x = blocks(width, bits);
    let num_blocks = blocks_x * blocks(height, bits);
    let max_groups = params.max_groups.clamp(1, MAX_GROUPS);

    let mut block_histograms: Vec<Histogram> = (0..num_blocks)
        .map(|_| Histogram::new(cache_bits))
        .collect();
    let _ = for_each_placed_symbol::<()>(refs, argb, width, cache_bits, |x, y, symbol| {
        block_histograms[(y >> bits) * blocks_x + (x >> bits)].add(symbol);
        Ok(())
    });
    // Blocks covered by backward references that start elsewhere have no
    // symbols of their own.
    let used_blocks: Vec<usize> = (0..num_blocks)
        .filter(|&block| block_histograms[block].green.iter().any(|&count| count > 0))
        .collect();

    let mut clusters = merge_clusters(&block_histograms, &used_blocks, cache_bits, max_groups);
    let block_symbols: Vec<Vec<(u16, f32)>> = used_blocks
        .iter()
        .map(|&block| used_symbols(&block_histograms[block]))
        .collect();
    let mut block_groups = assign_blocks(num_blocks, &used_blocks, &block_symbols, &clusters);
    for _ in 0..params.refinements {
        // The groups as the blocks left them may now be worth merging.
        let mut regrouped: Vec<Histogram> = clusters
            .iter()
            .map(|_| Histogram::new(cache_bits))
            .collect();
        for &block in &used_blocks {
            regrouped[block_groups[block]].add_histogram(&block_histograms[block]);
        }
        let mut regrouped: Vec<Cluster> = regrouped
            .into_iter()
            .filter(|histogram| histogram.green.iter().any(|&count| count > 0))
            .map(Cluster::new)
            .collect();
        greedy_merge(&mut regrouped, max_groups);
        clusters = regrouped
            .into_iter()
            .map(|cluster| cluster.histogram)
            .collect();
        block_groups = assign_blocks(num_blocks, &used_blocks, &block_symbols, &clusters);
    }

    // Each group's histogram is rebuilt from the blocks it ended up with; the
    // groups left without blocks are dropped.
    let mut histograms: Vec<Histogram> = Vec::new();
    let mut renumbered = vec![u16::MAX; clusters.len()];
    let block_groups = block_groups
        .into_iter()
        .zip(&block_histograms)
        .map(|(group, histogram)| {
            if renumbered[group] == u16::MAX {
                renumbered[group] = histograms.len() as u16;
                histograms.push(Histogram::new(cache_bits));
            }
            let group = renumbered[group];
            histograms[usize::from(group)].add_histogram(histogram);
            group
        })
        .collect();
    Clusters {
        bits,
        blocks_x,
        block_groups,
        histograms,
    }
}

/// A histogram being clustered, with its estimated cost.
struct Cluster {
    histogram: Histogram,
    /// Number of symbols of each of the five alphabets.
    totals: [u32; 5],
    /// The used symbols of each of the five alphabets, in increasing order.
    used: [Vec<u16>; 5],
    /// Estimated bits of each of the five codes and the symbols they code.
    costs: [f64; 5],
}

impl Cluster {
    fn new(histogram: Histogram) -> Self {
        let mut cluster = Self {
            histogram,
            totals: [0; 5],
            used: Default::default(),
            costs: [0.0; 5],
        };
        cluster.update();
        cluster
    }

    /// Recomputes what derives from the histogram.
    fn update(&mut self) {
        let alphabets = self.histogram.alphabets();
        self.totals = alphabets.map(|counts| counts.iter().sum());
        self.used = alphabets.map(|counts| {
            (0..counts.len() as u16)
                .filter(|&symbol| counts[usize::from(symbol)] > 0)
                .collect::<Vec<_>>()
        });
        self.costs = std::array::from_fn(|alphabet| {
            population_bits(alphabets[alphabet], self.totals[alphabet])
        });
    }

    fn cost(&self) -> f64 {
        self.costs.iter().sum()
    }

    /// Estimated cost of the merge of `self` and `other`.
    fn merged_cost(&self, other: &Self) -> f64 {
        let (alphabets, other_alphabets) =
            (self.histogram.alphabets(), other.histogram.alphabets());
        (0..5)
            .map(|alphabet| {
                let (used, other_used) = (&self.used[alphabet], &other.used[alphabet]);
                if other_used.is_empty() {
                    self.costs[alphabet]
                } else if used.is_empty() {
                    other.costs[alphabet]
                } else if used.len() == 1 && used == other_used {
                    // Opaque alpha, for example, stays a single symbol.
                    SINGLE_SYMBOL_BITS
                } else {
                    // Only the symbols either side uses can be counted.
                    let (counts, other_counts) = (alphabets[alphabet], other_alphabets[alphabet]);
                    let mut population = Population::new();
                    let (mut i, mut j) = (0, 0);
                    while i < used.len() || j < other_used.len() {
                        let a = used.get(i).copied().unwrap_or(u16::MAX);
                        let b = other_used.get(j).copied().unwrap_or(u16::MAX);
                        let symbol = a.min(b);
                        i += usize::from(a == symbol);
                        j += usize::from(b == symbol);
                        let symbol = usize::from(symbol);
                        population.add(symbol, counts[symbol] + other_counts[symbol]);
                    }
                    population.bits(counts.len(), self.totals[alphabet] + other.totals[alphabet])
                }
            })
            .sum()
    }

    /// Bits saved by merging `self` and `other`; negative if merging costs bits.
    fn merge_gain(&self, other: &Self) -> f64 {
        self.cost() + other.cost() - self.merged_cost(other)
    }

    fn merge(&mut self, other: &Self) {
        self.histogram.add_histogram(&other.histogram);
        self.update();
    }
}

/// Clusters the histograms of `used_blocks` into at most `max_groups`
/// clusters, merging while the estimated cost shrinks.
fn merge_clusters(
    block_histograms: &[Histogram],
    used_blocks: &[usize],
    cache_bits: u8,
    max_groups: usize,
) -> Vec<Histogram> {
    let mut clusters: Vec<Cluster> = bin_by_entropy(block_histograms, used_blocks);
    if clusters.is_empty() {
        return vec![Histogram::new(cache_bits)];
    }

    // Above the limit of the greedy merge, merge the best of a sample of
    // random pairs while that saves bits.
    let mut state = 0x2545_f491u32;
    let mut random = |bound: usize| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as usize % bound
    };
    while clusters.len() > MAX_GREEDY_CLUSTERS {
        let best = (0..SAMPLED_PAIRS)
            .filter_map(|_| {
                let (i, j) = (random(clusters.len()), random(clusters.len()));
                (i != j).then(|| (clusters[i].merge_gain(&clusters[j]), i.min(j), i.max(j)))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0));
        match best {
            Some((gain, i, j)) if gain > 0.0 => {
                let merged = clusters.swap_remove(j);
                clusters[i].merge(&merged);
            }
            _ => break,
        }
    }

    greedy_merge(&mut clusters, max_groups);
    clusters
        .into_iter()
        .map(|cluster| cluster.histogram)
        .collect()
}

/// Merges together the histograms of similar entropy while that saves bits,
/// as a cheap first reduction of their number.
fn bin_by_entropy(block_histograms: &[Histogram], used_blocks: &[usize]) -> Vec<Cluster> {
    let blocks: Vec<Cluster> = used_blocks
        .iter()
        .map(|&block| Cluster::new(block_histograms[block].clone()))
        .collect();
    if blocks.len() <= MAX_GREEDY_CLUSTERS {
        return blocks;
    }

    // The features are the estimated bits per symbol of green, red and blue,
    // each split into equal ranges between its smallest and largest value.
    let features: Vec<[f64; 3]> = blocks
        .iter()
        .map(|cluster| {
            let symbols = f64::from(cluster.histogram.green.iter().sum::<u32>());
            [0, 1, 2].map(|alphabet| cluster.costs[alphabet] / symbols)
        })
        .collect();
    let ranges: [(f64, f64); 3] = std::array::from_fn(|feature| {
        features
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), f| {
                (min.min(f[feature]), max.max(f[feature]))
            })
    });
    let bin = |features: &[f64; 3]| {
        features
            .iter()
            .zip(ranges)
            .fold(0, |bin, (&value, (min, max))| {
                let position = if max > min {
                    ((value - min) / (max - min) * BINS_PER_FEATURE as f64) as usize
                } else {
                    0
                };
                bin * BINS_PER_FEATURE + position.min(BINS_PER_FEATURE - 1)
            })
    };

    // Each bin keeps one cluster that absorbs its histograms when that saves
    // bits; the others stay clusters of their own.
    let mut bin_clusters: Vec<Option<usize>> = vec![None; BINS_PER_FEATURE.pow(3)];
    let mut clusters: Vec<Cluster> = Vec::new();
    for (cluster, features) in blocks.into_iter().zip(&features) {
        let bin = bin(features);
        match bin_clusters[bin] {
            Some(index) if clusters[index].merge_gain(&cluster) > 0.0 => {
                clusters[index].merge(&cluster);
            }
            Some(_) => clusters.push(cluster),
            None => {
                bin_clusters[bin] = Some(clusters.len());
                clusters.push(cluster);
            }
        }
    }
    clusters
}

/// A candidate merge of clusters `i` and `j`, valid while neither changed.
struct Pair {
    gain: f64,
    i: usize,
    j: usize,
    versions: (u32, u32),
}

impl PartialEq for Pair {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Pair {}

impl PartialOrd for Pair {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Pair {
    fn cmp(&self, other: &Self) -> Ordering {
        // Equal gains prefer the earlier clusters, for a deterministic order.
        self.gain
            .total_cmp(&other.gain)
            .then_with(|| (other.i, other.j).cmp(&(self.i, self.j)))
    }
}

/// Repeatedly merges the pair of clusters that saves the most bits, while
/// merging saves bits or there are more than `max_groups` clusters.
fn greedy_merge(clusters: &mut Vec<Cluster>, max_groups: usize) {
    let mut alive: Vec<bool> = vec![true; clusters.len()];
    let mut versions: Vec<u32> = vec![0; clusters.len()];
    let mut count = clusters.len();
    let pair = |clusters: &[Cluster], versions: &[u32], i: usize, j: usize| Pair {
        gain: clusters[i].merge_gain(&clusters[j]),
        i,
        j,
        versions: (versions[i], versions[j]),
    };
    let mut pairs: BinaryHeap<Pair> = (0..clusters.len())
        .flat_map(|j| (0..j).map(move |i| (i, j)))
        .map(|(i, j)| pair(clusters, &versions, i, j))
        .collect();
    while let Some(best) = pairs.pop() {
        let Pair { gain, i, j, .. } = best;
        if !alive[i] || !alive[j] || best.versions != (versions[i], versions[j]) {
            continue;
        }
        if gain <= 0.0 && count <= max_groups {
            break;
        }
        // Pairs are ordered, so i < j.
        let (low, high) = clusters.split_at_mut(j);
        low[i].merge(&high[0]);
        alive[j] = false;
        versions[i] += 1;
        count -= 1;
        for k in (0..clusters.len()).filter(|&k| alive[k] && k != i) {
            pairs.push(pair(clusters, &versions, i.min(k), i.max(k)));
        }
    }
    let mut index = 0;
    clusters.retain(|_| {
        index += 1;
        alive[index - 1]
    });
}

/// The used symbols of a histogram and their counts, the symbols of its five
/// alphabets numbered one after the other.
fn used_symbols(histogram: &Histogram) -> Vec<(u16, f32)> {
    let mut symbols = Vec::new();
    let mut first = 0;
    for counts in histogram.alphabets() {
        for (symbol, &count) in counts.iter().enumerate() {
            if count > 0 {
                symbols.push(((first + symbol) as u16, count as f32));
            }
        }
        first += counts.len();
    }
    symbols
}

/// Assigns each block to the cluster that codes its symbols in the fewest
/// bits. `block_symbols` holds the [`used_symbols`] of each of the
/// `used_blocks`; the other blocks have no symbols, and take the group of the
/// block before them.
fn assign_blocks(
    num_blocks: usize,
    used_blocks: &[usize],
    block_symbols: &[Vec<(u16, f32)>],
    clusters: &[Histogram],
) -> Vec<usize> {
    // Bits of each symbol under each cluster's statistics. A symbol a cluster
    // has never seen would need a longer code: it costs as much as one seen
    // once.
    let table = log2_table();
    let symbol_bits: Vec<Vec<f32>> = clusters
        .iter()
        .map(|histogram| {
            let mut bits = Vec::new();
            for counts in histogram.alphabets() {
                let total: u32 = counts.iter().sum();
                let log_total = log2(table, total.max(1));
                bits.extend(
                    counts
                        .iter()
                        .map(|&count| (log_total - log2(table, count.max(1))) as f32),
                );
            }
            bits
        })
        .collect();

    let mut block_groups = vec![0; num_blocks];
    let mut used = used_blocks.iter().zip(block_symbols).peekable();
    for block in 0..num_blocks {
        let previous = if block > 0 {
            block_groups[block - 1]
        } else {
            0
        };
        let Some((_, symbols)) = used.next_if(|&(&used_block, _)| used_block == block) else {
            block_groups[block] = previous;
            continue;
        };
        let cost = |cluster: usize| -> f32 {
            let bits = &symbol_bits[cluster];
            symbols
                .iter()
                .map(|&(symbol, count)| count * bits[usize::from(symbol)])
                .sum()
        };
        // Ties keep the group of the previous block, which makes the entropy
        // image cheaper.
        let mut best = (cost(previous), previous);
        for cluster in 0..clusters.len() {
            let cluster_cost = cost(cluster);
            if cluster_cost < best.0 {
                best = (cluster_cost, cluster);
            }
        }
        block_groups[block] = best.1;
    }
    block_groups
}

/// Counts below this have their logarithm in a table.
const LOG2_TABLE_SIZE: usize = 1 << 12;

/// Base-2 logarithm of `count`, which must not be zero.
#[inline(always)]
fn log2(table: &[f32; LOG2_TABLE_SIZE], count: u32) -> f64 {
    match table.get(count as usize) {
        Some(&log) => f64::from(log),
        None => f64::from(count).log2(),
    }
}

fn log2_table() -> &'static [f32; LOG2_TABLE_SIZE] {
    static TABLE: OnceLock<[f32; LOG2_TABLE_SIZE]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|count| (count as f64).log2() as f32))
}

// The constants of the estimate were tuned on the test images, for the
// smallest output rather than the closest estimate: below what codes actually
// cost, the description makes the clustering keep more groups, which pays
// off.

/// Bits of the code length code, before the code lengths themselves.
const CODE_LENGTH_CODE_BITS: f64 = 20.0;
/// Bits of a non-zero code length.
const CODE_LENGTH_BITS: f64 = 2.5;
/// Bits of a zero code length written as is.
const ZERO_LENGTH_BITS: f64 = 2.0;
/// How far the estimate of the symbols moves from their entropy towards the
/// lower bound of a prefix code, where that bound is higher.
const HUFFMAN_BOUND_WEIGHT: f64 = 0.6;

/// Estimated cost, in bits, of the symbols counted by `counts`, which sum to
/// `total`, and of the prefix code that codes them: their entropy, plus the
/// description of the code, estimated from the number of used symbols and the
/// runs of unused ones, which the format codes with repeat codes.
fn population_bits(counts: &[u32], total: u32) -> f64 {
    let mut population = Population::new();
    for (symbol, &count) in counts.iter().enumerate() {
        if count > 0 {
            population.add(symbol, count);
        }
    }
    population.bits(counts.len(), total)
}

/// The estimate of [`population_bits`], accumulated over the used symbols
/// alone.
struct Population {
    table: &'static [f32; LOG2_TABLE_SIZE],
    used: usize,
    sum_count_log_count: f64,
    zero_runs_bits: f64,
    max_count: u32,
    /// The symbol after the last one added.
    next: usize,
}

impl Population {
    fn new() -> Self {
        Self {
            table: log2_table(),
            used: 0,
            sum_count_log_count: 0.0,
            zero_runs_bits: 0.0,
            max_count: 0,
            next: 0,
        }
    }

    /// Adds a used symbol, which must come after those already added.
    #[inline(always)]
    fn add(&mut self, symbol: usize, count: u32) {
        debug_assert!(symbol >= self.next && count > 0);
        self.zero_runs_bits += zero_run_bits(symbol - self.next);
        self.next = symbol + 1;
        self.used += 1;
        self.sum_count_log_count += f64::from(count) * log2(self.table, count);
        self.max_count = self.max_count.max(count);
    }

    /// The estimate for an alphabet of `alphabet_size` symbols whose counts
    /// sum to `total`.
    fn bits(mut self, alphabet_size: usize, total: u32) -> f64 {
        self.zero_runs_bits += zero_run_bits(alphabet_size - self.next);
        let log_total = if total > 0 {
            log2(self.table, total)
        } else {
            0.0
        };
        let total = f64::from(total);
        match self.used {
            // A simple code with one symbol: a few bits, and nothing per symbol.
            0 | 1 => SINGLE_SYMBOL_BITS,
            // A simple code with two symbols: one bit per symbol.
            2 => 20.0 + total,
            // A prefix code spends at least one bit per symbol.
            _ => {
                let entropy = (total * log_total - self.sum_count_log_count).max(total);
                // With three symbols or more, the most frequent one takes at
                // least one bit and the others at least two: where that bound
                // is above the entropy, the code mostly costs more than it.
                let bound = 2.0 * total - f64::from(self.max_count);
                let entropy = if bound > entropy {
                    entropy + HUFFMAN_BOUND_WEIGHT * (bound - entropy)
                } else {
                    entropy
                };
                entropy
                    + CODE_LENGTH_CODE_BITS
                    + self.used as f64 * CODE_LENGTH_BITS
                    + self.zero_runs_bits
            }
        }
    }
}

/// Estimated cost of a code with at most one symbol.
const SINGLE_SYMBOL_BITS: f64 = 12.0;

/// Estimated bits of a run of `run` zero code lengths: code 17 writes 3 to 10
/// zeros with 3 extra bits, code 18 11 to 138 with 7.
fn zero_run_bits(run: usize) -> f64 {
    match run {
        0..=2 => run as f64 * ZERO_LENGTH_BITS,
        3..=10 => 3.0 + 3.0,
        _ => run.div_ceil(138) as f64 * (3.0 + 7.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::encoder::backward_refs::tokenize_runs;

    fn pseudo_random(seed: u32) -> impl FnMut() -> u32 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        }
    }

    /// An image whose left half is noise in green only and whose right half
    /// is noise in red and blue only, so that the halves want different codes.
    fn two_halves(width: usize, height: usize) -> Vec<u32> {
        let mut next = pseudo_random(0x1234_5678);
        (0..width * height)
            .map(|pos| {
                let noise = next();
                if pos % width < width / 2 {
                    noise & 0x0000_ff00
                } else {
                    noise & 0x00ff_00ff
                }
            })
            .collect()
    }

    const PARAMS: MetaPrefixParams = MetaPrefixParams {
        block_bits: 3,
        max_blocks: 4096,
        refinements: 2,
        max_groups: 256,
    };

    #[test]
    fn symbols_are_placed_where_they_start() {
        let width = 7;
        let mut next = pseudo_random(0x9e37_79b9);
        // Runs of all lengths, some crossing rows, and repeated colors for
        // the cache.
        let argb: Vec<u32> = (0..200).map(|_| next() % 5).collect();
        let refs = tokenize_runs(&argb).refs;
        for cache_bits in [0, 1, 4] {
            let mut pos = 0;
            for_each_placed_symbol::<()>(&refs, &argb, width, cache_bits, |x, y, symbol| {
                assert_eq!((x, y), (pos % width, pos / width));
                pos += match symbol {
                    Symbol::Copy(backward_ref) => usize::from(backward_ref.len),
                    Symbol::Literal(_) | Symbol::CacheIndex(_) => 1,
                };
                Ok(())
            })
            .unwrap();
            assert_eq!(pos, argb.len());
        }
    }

    #[test]
    fn groups_follow_the_image() {
        let (width, height) = (64, 32);
        let argb = two_halves(width, height);
        let refs = tokenize_runs(&argb).refs;
        let clusters = cluster_histograms(&refs, &argb, width, 0, PARAMS);
        assert_eq!(clusters.bits, 3);
        assert_eq!(clusters.blocks_x, 8);
        assert_eq!(clusters.histograms.len(), 2);
        // Every block of a half is in the same group, the halves in different
        // ones.
        let group = |x: usize, y: usize| clusters.block_groups[y * 8 + x];
        for y in 0..4 {
            for x in 0..8 {
                assert_eq!(group(x, y), group(x / 4 * 4, 0), "block ({x}, {y})");
            }
        }
        assert_ne!(group(0, 0), group(4, 0));
    }

    #[test]
    fn group_histograms_count_every_symbol() {
        let (width, height) = (45, 37);
        let argb = two_halves(width, height);
        let refs = tokenize_runs(&argb).refs;
        for cache_bits in [0, 3] {
            let clusters = cluster_histograms(&refs, &argb, width, cache_bits, PARAMS);
            let mut total = Histogram::new(cache_bits);
            for histogram in &clusters.histograms {
                total.add_histogram(histogram);
            }
            assert_eq!(total, Histogram::from_refs(&refs, &argb, cache_bits));
        }
        let clusters = cluster_histograms(&refs, &argb, width, 0, PARAMS);
        assert_eq!(
            clusters.block_groups.len(),
            blocks(width, clusters.bits) * blocks(height, clusters.bits)
        );
        assert!(clusters
            .block_groups
            .iter()
            .all(|&group| usize::from(group) < clusters.histograms.len()));
    }

    #[test]
    fn max_groups_is_respected() {
        let (width, height) = (64, 64);
        let mut next = pseudo_random(0x2545_f491);
        // Each block has its own narrow range of values, so that keeping
        // them apart is tempting.
        let argb: Vec<u32> = (0..width * height)
            .map(|pos| {
                let block = (pos / width / 8) * 8 + pos % width / 8;
                (block as u32 * 4 + next() % 4) * 0x0001_0101
            })
            .collect();
        let refs = tokenize_runs(&argb).refs;
        for max_groups in [1, 2, 5] {
            let params = MetaPrefixParams {
                max_groups,
                ..PARAMS
            };
            let clusters = cluster_histograms(&refs, &argb, width, 0, params);
            assert!(clusters.histograms.len() <= max_groups);
        }
    }

    #[test]
    fn large_images_use_larger_blocks() {
        let (width, height) = (1000, 300);
        let argb = vec![0; width * height];
        let refs = tokenize_runs(&argb).refs;
        let params = MetaPrefixParams {
            block_bits: 2,
            max_blocks: 100,
            ..PARAMS
        };
        let clusters = cluster_histograms(&refs, &argb, width, 0, params);
        // 6 bits gives 16 by 5 blocks; 5 bits would give 32 by 10.
        assert_eq!(clusters.bits, 6);
        assert_eq!(clusters.block_groups.len(), 80);
    }

    #[test]
    fn estimate_prefers_skewed_counts() {
        let uniform = population_bits(&[10; 8], 80);
        let skewed = population_bits(&[73, 1, 1, 1, 1, 1, 1, 1], 80);
        assert!(skewed < uniform);
        // A single symbol costs nothing per symbol.
        assert_eq!(population_bits(&[0, 1000, 0], 1000), SINGLE_SYMBOL_BITS);
        // A prefix code spends at least one bit per symbol.
        assert!(population_bits(&[998, 1, 1], 1000) >= 1000.0);
    }
}
