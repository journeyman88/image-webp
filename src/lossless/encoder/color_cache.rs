//! Color cache: recently used colors, which can be written as a short index
//! instead of a full literal.

use std::convert::Infallible;

use super::backward_refs::{BackwardRef, BackwardRefs};
use super::Histogram;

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

    /// Same as `lookup_and_insert`, with `hash` precomputed by [`hash`].
    #[inline]
    fn lookup_and_insert_hashed(&mut self, argb: u32, hash: u32) -> Option<usize> {
        let index = (hash >> self.shift) as usize;
        if self.colors[index] == argb {
            Some(index)
        } else {
            self.colors[index] = argb;
            None
        }
    }

    #[inline]
    fn insert_hashed(&mut self, argb: u32, hash: u32) {
        self.colors[(hash >> self.shift) as usize] = argb;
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
/// cache bits from 0 (no cache) to `MAX_CACHE_BITS`.
///
/// All sizes are simulated in a single pass: each starts from the histogram
/// without cache, and every cache hit moves one pixel from the literal
/// symbols to a cache index.
pub(super) fn histograms_for_cache_sizes(refs: &BackwardRefs, argb: &[u32]) -> Vec<Histogram> {
    let base = Histogram::from_refs(refs, argb, 0);
    let mut histograms: Vec<Histogram> = (0..=MAX_CACHE_BITS)
        .map(|bits| base.with_cache_bits(bits))
        .collect();
    let mut caches: Vec<ColorCache> = (1..=MAX_CACHE_BITS).map(ColorCache::new).collect();

    for segment in refs.segments(argb) {
        for &pixel in segment.literals {
            let hash = hash(pixel);
            for (cache, histogram) in caches.iter_mut().zip(&mut histograms[1..]) {
                if let Some(index) = cache.lookup_and_insert_hashed(pixel, hash) {
                    histogram.move_literal_to_cache(pixel, index);
                }
            }
        }
        for &pixel in segment.copied {
            let hash = hash(pixel);
            for cache in &mut caches {
                cache.insert_hashed(pixel, hash);
            }
        }
    }
    histograms
}

#[cfg(test)]
mod tests {
    use super::super::lz77::parse_lz77;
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
        let refs = parse_lz77(&argb, 50);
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
        for (len, colors, width) in [(1, 1, 1), (3000, 2, 30), (8000, 50, 100), (8000, 4000, 64)] {
            let argb = pseudo_random_image(len, colors);
            let refs = parse_lz77(&argb, width);
            let histograms = histograms_for_cache_sizes(&refs, &argb);
            for (bits, histogram) in histograms.iter().enumerate() {
                assert_eq!(
                    *histogram,
                    Histogram::from_refs(&refs, &argb, bits as u8),
                    "cache bits {bits}"
                );
            }
        }
    }
}
