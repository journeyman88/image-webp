//! LZ77 parsing with a hash chain.

use super::backward_refs::{BackwardRefs, DistanceCodes, MAX_COPY_LENGTH, MAX_DISTANCE};

/// Number of bits of the hash of two consecutive pixels.
const HASH_BITS: u32 = 18;

/// Maximum number of earlier positions examined when looking for a match.
///
/// Measured on the test images: going from 8 to 48 saves under 0.2% of the
/// output size but nearly doubles the encoding time.
const MAX_CHAIN_LENGTH: usize = 8;

/// Shortest match emitted as a backward reference; shorter ones are written
/// as literals.
///
/// Measured on the test images: with the cheap distance codes of nearby pixels
/// even 2-pixel copies pay off, about 1% smaller output than with 3.
const MIN_MATCH_LENGTH: usize = 2;

/// Marks the end of a hash chain.
const NO_POSITION: u32 = u32::MAX;

/// A candidate backward reference for one position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Match {
    len: usize,
    code: u32,
}

impl Match {
    const NONE: Self = Self {
        len: 0,
        code: u32::MAX,
    };
}

/// Hash of two consecutive pixels.
#[inline]
fn hash_pair(first: u32, second: u32) -> usize {
    let key = ((u64::from(second) << 32) | u64::from(first)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (key >> (64 - HASH_BITS)) as usize
}

/// Number of equal pixels at `source` and `pos`, up to `max_len`.
#[inline]
fn match_length(argb: &[u32], source: usize, pos: usize, max_len: usize) -> usize {
    argb[source..source + max_len]
        .iter()
        .zip(&argb[pos..pos + max_len])
        .take_while(|(a, b)| a == b)
        .count()
}

/// Finds the best backward reference for any position of an image.
struct MatchFinder<'a> {
    argb: &'a [u32],
    width: usize,
    /// For each position, the previous position whose next two pixels have the
    /// same hash, or `NO_POSITION`.
    previous: Vec<u32>,
    distance_codes: DistanceCodes,
}

impl<'a> MatchFinder<'a> {
    fn new(argb: &'a [u32], width: usize) -> Self {
        let mut head = vec![NO_POSITION; 1 << HASH_BITS];
        let mut previous = vec![NO_POSITION; argb.len()];
        for (pos, pair) in argb.windows(2).enumerate() {
            let hash = hash_pair(pair[0], pair[1]);
            previous[pos] = head[hash];
            head[hash] = pos as u32;
        }
        Self {
            argb,
            width,
            previous,
            distance_codes: DistanceCodes::new(width),
        }
    }

    /// Returns the longest match for `pos`, preferring the cheapest distance
    /// code among matches of equal length.
    fn find(&self, pos: usize) -> Match {
        let max_len = MAX_COPY_LENGTH.min(self.argb.len() - pos);
        let mut best = Match::NONE;
        if max_len < MIN_MATCH_LENGTH {
            return best;
        }

        let consider = |distance: usize, best: &mut Match| {
            let source = pos - distance;
            // A longer match must also agree on the pixel after the current best.
            if best.len > 0 && self.argb[source + best.len] != self.argb[pos + best.len] {
                return;
            }
            let len = match_length(self.argb, source, pos, max_len);
            if len == 0 || len < best.len {
                return;
            }
            let code = self.distance_codes.code(distance);
            if len > best.len || code < best.code {
                *best = Match { len, code };
            }
        };

        // The pixels to the left and above have the cheapest distance codes and
        // are often the best match, so try them before the hash chain.
        for distance in [1, self.width] {
            if distance <= pos && best.len < max_len {
                consider(distance, &mut best);
            }
        }

        let mut candidate = self.previous[pos];
        let mut remaining = MAX_CHAIN_LENGTH;
        while candidate != NO_POSITION && remaining > 0 && best.len < max_len {
            let distance = pos - candidate as usize;
            if distance > MAX_DISTANCE {
                break;
            }
            consider(distance, &mut best);
            candidate = self.previous[candidate as usize];
            remaining -= 1;
        }
        best
    }
}

/// Parses the image with LZ77, using a hash chain to find matches and one step
/// of lazy matching: a match is deferred when the next pixel starts a longer one.
pub(super) fn parse_lz77(argb: &[u32], width: usize) -> BackwardRefs {
    let finder = MatchFinder::new(argb, width);
    let mut refs = BackwardRefs::default();
    let mut pending = None;
    let mut pos = 0;
    while pos < argb.len() {
        let current = pending.take().unwrap_or_else(|| finder.find(pos));
        if current.len < MIN_MATCH_LENGTH {
            pos += 1;
            continue;
        }
        if pos + 1 < argb.len() {
            let next = finder.find(pos + 1);
            if next.len > current.len {
                // Emit a literal and reconsider from the next pixel.
                pending = Some(next);
                pos += 1;
                continue;
            }
        }
        refs.push(pos, current.len, current.code);
        pos += current.len;
    }
    refs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decoder-side mapping from distance code to distance.
    fn code_to_distance(code: u32, width: usize) -> usize {
        if code > 120 {
            (code - 120) as usize
        } else {
            let (dx, dy) = crate::lossless::DISTANCE_MAP[code as usize - 1];
            (i64::from(dx) + i64::from(dy) * width as i64).max(1) as usize
        }
    }

    /// Rebuilds the image from the parsed stream as a decoder would.
    fn decode(refs: &BackwardRefs, argb: &[u32], width: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(argb.len());
        for segment in refs.segments(argb) {
            out.extend_from_slice(segment.literals);
            if let Some(r) = segment.backward_ref {
                let distance = code_to_distance(r.code, width);
                assert!(distance <= out.len());
                for _ in 0..r.len {
                    out.push(out[out.len() - distance]);
                }
            }
        }
        out
    }

    fn pseudo_random(seed: u32) -> impl FnMut() -> u32 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        }
    }

    fn check(argb: &[u32], width: usize) -> BackwardRefs {
        let refs = parse_lz77(argb, width);
        assert_eq!(decode(&refs, argb, width), argb);
        refs
    }

    #[test]
    fn empty_and_tiny() {
        check(&[], 1);
        check(&[1], 1);
        check(&[1, 1], 2);
        check(&[1, 1, 1, 1], 4);
    }

    #[test]
    fn uniform_image() {
        let argb = vec![42; 100 * 100];
        let refs = check(&argb, 100);
        // One literal, then copies of maximum length.
        let segments: Vec<_> = refs.segments(&argb).collect();
        assert_eq!(segments[0].literals.len(), 1);
        assert!(segments
            .iter()
            .all(|s| s.backward_ref.map_or(true, |r| r.len > 1)));
    }

    #[test]
    fn repeated_rows_use_the_row_above() {
        let width = 64;
        let mut next = pseudo_random(1);
        let row: Vec<u32> = (0..width).map(|_| next()).collect();
        let argb: Vec<u32> = row.iter().copied().cycle().take(width * 20).collect();
        let refs = check(&argb, width);
        let segments: Vec<_> = refs.segments(&argb).collect();
        // The first row is literal, the rest is copied from the row above.
        assert_eq!(segments[0].literals.len(), width);
        assert_eq!(segments[0].backward_ref.unwrap().code, 1);
    }

    #[test]
    fn random_images_with_repeats() {
        let mut next = pseudo_random(7);
        for width in [1, 3, 17, 128] {
            // Few distinct values make many short and long matches.
            let palette: Vec<u32> = (0..5).map(|_| next()).collect();
            let argb: Vec<u32> = (0..width * 97)
                .map(|_| palette[next() as usize % palette.len()])
                .collect();
            check(&argb, width);

            // Repeated blocks at varying distances, some beyond the plane codes.
            let block: Vec<u32> = (0..300).map(|_| next()).collect();
            let mut argb = Vec::new();
            for i in 0..40 {
                argb.extend_from_slice(&block[i % 7..]);
                argb.push(next());
            }
            check(&argb, width);
        }
    }

    #[test]
    fn long_matches_are_split() {
        let mut next = pseudo_random(3);
        let block: Vec<u32> = (0..3 * MAX_COPY_LENGTH).map(|_| next()).collect();
        let argb = [block.clone(), block].concat();
        let refs = check(&argb, 1000);
        assert!(refs.segments(&argb).all(|s| s
            .backward_ref
            .map_or(true, |r| usize::from(r.len) <= MAX_COPY_LENGTH)));
    }
}
