//! Color cache: recently used colors, which can be written as a short index
//! instead of a full literal.

use std::convert::Infallible;

use super::backward_refs::{BackwardRef, BackwardRefs};
use super::{Histogram, NUM_GREEN_SYMBOLS};

/// Largest color cache tried, in bits. The format allows 11, but like libwebp
/// we stop at 10: larger caches rarely pay for their bigger alphabet.
pub(super) const MAX_CACHE_BITS: u8 = 10;

/// Multiplier of the color cache hash, as defined by the format.
const HASH_MULTIPLIER: u32 = 0x1e35_a7bd;

/// The color cache as the decoder maintains it: every decoded pixel is
/// inserted at the slot given by the hash of its ARGB value.
pub(super) struct ColorCache {
    shift: u32,
    colors: Vec<u32>,
}

impl ColorCache {
    pub(super) fn new(bits: u8) -> Self {
        debug_assert!((1..=11).contains(&bits));
        Self {
            shift: 32 - u32::from(bits),
            // The decoder starts with all entries set to zero.
            colors: vec![0; 1 << bits],
        }
    }

    /// Returns the index of `argb` if it is in the cache, and inserts it.
    #[inline]
    pub(super) fn lookup_and_insert(&mut self, argb: u32) -> Option<usize> {
        self.lookup_and_insert_hashed(argb, hash(argb))
    }

    #[inline]
    pub(super) fn insert(&mut self, argb: u32) {
        self.insert_hashed(argb, hash(argb));
    }

    /// Index of the slot for a color with `hash` precomputed by [`hash`].
    #[inline]
    fn slot(&self, hash: u32) -> usize {
        (hash >> self.shift) as usize
    }

    /// Same as `lookup_and_insert`, with `hash` precomputed by [`hash`].
    #[inline]
    fn lookup_and_insert_hashed(&mut self, argb: u32, hash: u32) -> Option<usize> {
        let index = self.slot(hash);
        if self.colors[index] == argb {
            Some(index)
        } else {
            self.colors[index] = argb;
            None
        }
    }

    #[inline]
    fn insert_hashed(&mut self, argb: u32, hash: u32) {
        let index = self.slot(hash);
        self.colors[index] = argb;
    }
}

/// Hash of a color; a cache of `bits` bits uses its top `bits` bits as index.
#[inline]
const fn hash(argb: u32) -> u32 {
    argb.wrapping_mul(HASH_MULTIPLIER)
}

/// One symbol of the entropy-coded pixel stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Symbol {
    /// A pixel written channel by channel, packed as ARGB.
    Literal(u32),
    /// A pixel found in the color cache at this index.
    CacheIndex(usize),
    Copy(BackwardRef),
}

/// Calls `f` with every symbol of `refs`, using a color cache of `cache_bits`
/// bits (0 for none).
///
/// Counting and writing both go through this function, so they always make the
/// same cache decisions.
pub(super) fn for_each_symbol<E>(
    refs: &BackwardRefs,
    argb: &[u32],
    cache_bits: u8,
    mut f: impl FnMut(Symbol) -> Result<(), E>,
) -> Result<(), E> {
    if cache_bits == 0 {
        for segment in refs.segments(argb) {
            for &pixel in segment.literals {
                f(Symbol::Literal(pixel))?;
            }
            if let Some(backward_ref) = segment.backward_ref {
                f(Symbol::Copy(backward_ref))?;
            }
        }
        return Ok(());
    }

    let mut cache = ColorCache::new(cache_bits);
    for segment in refs.segments(argb) {
        for &pixel in segment.literals {
            match cache.lookup_and_insert(pixel) {
                Some(index) => f(Symbol::CacheIndex(index))?,
                None => f(Symbol::Literal(pixel))?,
            }
        }
        if let Some(backward_ref) = segment.backward_ref {
            f(Symbol::Copy(backward_ref))?;
            // The decoder inserts copied pixels too.
            for &pixel in segment.copied {
                cache.insert(pixel);
            }
        }
    }
    Ok(())
}

/// Calls `f` with every symbol of `refs`, for computations that cannot fail.
pub(super) fn visit_symbols(
    refs: &BackwardRefs,
    argb: &[u32],
    cache_bits: u8,
    mut f: impl FnMut(Symbol),
) {
    let result = for_each_symbol(refs, argb, cache_bits, |symbol| {
        f(symbol);
        Ok::<(), Infallible>(())
    });
    match result {
        Ok(()) => {}
        Err(never) => match never {},
    }
}

/// Returns the histogram of `refs` for every color cache size, indexed by
/// cache bits from 0 (no cache) to `max_bits`, at most `MAX_CACHE_BITS`.
/// `base` must be the histogram of `refs` without cache.
///
/// All sizes are simulated in a single pass, relying on hits being monotonic in
/// the cache size: a color found in the cache of `b` bits is also found in
/// every larger one. (Its slot in the larger cache is its slot in the smaller
/// one plus more hash bits, so any color that evicted it from the larger cache
/// would have evicted it from the smaller one too.) Each literal is therefore
/// looked up from the smallest cache to the first hit, and counted once, under
/// that size; the histogram of each size is then `base` minus the hits of all
/// sizes up to it.
pub(super) fn histograms_for_cache_sizes(
    refs: &BackwardRefs,
    argb: &[u32],
    base: &Histogram,
    max_bits: u8,
) -> Vec<Histogram> {
    debug_assert!(*base == Histogram::from_refs(refs, argb, 0));
    assert!(max_bits <= MAX_CACHE_BITS);
    if max_bits == 0 {
        return vec![base.clone()];
    }
    let mut caches: Vec<ColorCache> = (1..=max_bits).map(ColorCache::new).collect();
    // hits[i]: literals whose smallest cache holding them is caches[i].
    let mut hits: Vec<CacheHits> = (1..=max_bits).map(|_| CacheHits::new()).collect();

    for segment in refs.segments(argb) {
        for &pixel in segment.literals {
            let hash = hash(pixel);
            if let Some(first_hit) = insert_until_hit(&mut caches, pixel, hash) {
                hits[first_hit].add(pixel, hash);
            }
        }
        for &pixel in segment.copied {
            insert_until_hit(&mut caches, pixel, hash(pixel));
        }
    }

    let mut histograms = Vec::with_capacity(usize::from(max_bits) + 1);
    histograms.push(base.clone());
    let mut cumulative_hits = CacheHits::new();
    for (bits, size_hits) in (1..=max_bits).zip(&hits) {
        cumulative_hits.accumulate(size_hits);
        histograms.push(cumulative_hits.apply(base, bits));
    }
    histograms
}

/// Inserts `pixel` into `caches`, ordered by size, from the smallest to the
/// first one that already holds it, and returns the index of that cache. By
/// monotonicity, all larger caches hold it too.
#[inline]
fn insert_until_hit(caches: &mut [ColorCache], pixel: u32, hash: u32) -> Option<usize> {
    for (i, cache) in caches.iter_mut().enumerate() {
        let slot = cache.slot(hash);
        if cache.colors[slot] == pixel {
            return Some(i);
        }
        cache.colors[slot] = pixel;
    }
    None
}

/// Literals found in the color cache, counted by channel value and by slot.
struct CacheHits {
    alpha: [u32; 256],
    red: [u32; 256],
    green: [u32; 256],
    blue: [u32; 256],
    /// Hits by slot of the largest cache; the slot in a cache of `b` bits is
    /// this slot shifted right by `MAX_CACHE_BITS - b`.
    slots: Vec<u32>,
}

impl CacheHits {
    fn new() -> Self {
        Self {
            alpha: [0; 256],
            red: [0; 256],
            green: [0; 256],
            blue: [0; 256],
            slots: vec![0; 1 << MAX_CACHE_BITS],
        }
    }

    #[inline]
    fn add(&mut self, argb: u32, hash: u32) {
        self.alpha[(argb >> 24) as usize] += 1;
        self.red[(argb >> 16) as usize & 0xff] += 1;
        self.green[(argb >> 8) as usize & 0xff] += 1;
        self.blue[argb as usize & 0xff] += 1;
        self.slots[(hash >> (32 - u32::from(MAX_CACHE_BITS))) as usize] += 1;
    }

    fn accumulate(&mut self, other: &Self) {
        let channels = [
            (&mut self.alpha, &other.alpha),
            (&mut self.red, &other.red),
            (&mut self.green, &other.green),
            (&mut self.blue, &other.blue),
        ];
        for (total, counts) in channels {
            total.iter_mut().zip(counts).for_each(|(t, c)| *t += c);
        }
        self.slots
            .iter_mut()
            .zip(&other.slots)
            .for_each(|(t, c)| *t += c);
    }

    /// Returns `base` with these hits moved from literals to cache indices of
    /// a cache of `cache_bits` bits.
    fn apply(&self, base: &Histogram, cache_bits: u8) -> Histogram {
        let mut histogram = base.with_cache_bits(cache_bits);
        let channels = [
            (&mut histogram.alpha[..], &self.alpha),
            (&mut histogram.red[..], &self.red),
            (&mut histogram.green[..256], &self.green),
            (&mut histogram.blue[..], &self.blue),
        ];
        for (counts, hits) in channels {
            counts.iter_mut().zip(hits).for_each(|(c, h)| *c -= h);
        }
        let shift = MAX_CACHE_BITS - cache_bits;
        for (slot, &count) in self.slots.iter().enumerate() {
            histogram.green[NUM_GREEN_SYMBOLS + (slot >> shift)] += count;
        }
        histogram
    }
}

#[cfg(test)]
mod tests {
    use super::super::lz77::{parse_lz77, tests::THOROUGH};
    use super::*;

    fn pseudo_random_image(len: usize, colors: u32) -> Vec<u32> {
        let mut state = 0x2545_f491u32;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state % colors).wrapping_mul(0x0101_0101) ^ 0x8000_0000
            })
            .collect()
    }

    #[test]
    fn cache_indices_resolve_to_the_pixel() {
        let argb = pseudo_random_image(5000, 300);
        let refs = parse_lz77(&argb, 50, THOROUGH).refs;
        for bits in 1..=11 {
            // Replay the decoder: every cache index must name the pixel it replaces.
            let mut decoder_cache = vec![0u32; 1 << bits];
            let insert = |cache: &mut Vec<u32>, pixel: u32| {
                cache[(pixel.wrapping_mul(HASH_MULTIPLIER) >> (32 - bits)) as usize] = pixel;
            };
            let mut pos = 0;
            visit_symbols(&refs, &argb, bits, |symbol| match symbol {
                Symbol::Literal(pixel) => {
                    assert_eq!(pixel, argb[pos]);
                    insert(&mut decoder_cache, pixel);
                    pos += 1;
                }
                Symbol::CacheIndex(index) => {
                    assert_eq!(decoder_cache[index], argb[pos]);
                    pos += 1;
                }
                Symbol::Copy(r) => {
                    for _ in 0..r.len {
                        insert(&mut decoder_cache, argb[pos]);
                        pos += 1;
                    }
                }
            });
            assert_eq!(pos, argb.len());
        }
    }

    #[test]
    fn single_pass_histograms_match_direct_counts() {
        let cases = [(1, 1, 1), (3000, 2, 30), (8000, 50, 100), (8000, 4000, 64)];
        for (len, colors, width) in cases {
            for with_zeros in [false, true] {
                let mut argb = pseudo_random_image(len, colors);
                if with_zeros {
                    // Black pixels start out in every cache slot.
                    argb.iter_mut().step_by(3).for_each(|p| *p = 0);
                }
                let parsed = parse_lz77(&argb, width, THOROUGH);
                let (refs, base) = (parsed.refs, parsed.histogram);
                assert_eq!(base, Histogram::from_refs(&refs, &argb, 0));
                let histograms = histograms_for_cache_sizes(&refs, &argb, &base, MAX_CACHE_BITS);
                for (bits, histogram) in histograms.iter().enumerate() {
                    assert_eq!(
                        *histogram,
                        Histogram::from_refs(&refs, &argb, bits as u8),
                        "cache bits {bits}"
                    );
                }
                // Fewer sizes give the same histograms.
                for max_bits in [0, 1, 4] {
                    let fewer = histograms_for_cache_sizes(&refs, &argb, &base, max_bits);
                    assert_eq!(fewer[..], histograms[..=usize::from(max_bits)]);
                }
            }
        }
    }
}
