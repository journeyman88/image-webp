//! Parsing of the pixel stream into literals and backward references.
//!
//! The parser makes every decision about how the image is represented; the
//! entropy coding stage only counts and writes the resulting stream.

use super::Histogram;
use crate::lossless::DISTANCE_MAP;

/// Maximum length of a single backward reference.
pub(super) const MAX_COPY_LENGTH: usize = 4096;

/// Distance code of the pixel immediately to the left, i.e. plane code (1, 0).
pub(super) const PREVIOUS_PIXEL_CODE: u32 = 2;

/// Number of distance codes that refer to 2D offsets.
const NUM_PLANE_CODES: u32 = 120;

/// Largest distance a backward reference can have: distance codes are at most
/// `1 << 20` and linear distances are offset by `NUM_PLANE_CODES`.
pub(super) const MAX_DISTANCE: usize = (1 << 20) - NUM_PLANE_CODES as usize;

/// A backward reference, as written to the bitstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BackwardRef {
    /// Number of pixels copied, in `1..=MAX_COPY_LENGTH`.
    pub(super) len: u16,
    /// Distance code: 1..=120 are 2D plane codes, larger values are the
    /// linear distance plus 120.
    pub(super) code: u32,
}

/// A backward reference placed at pixel index `pos`.
#[derive(Clone, Copy, Debug)]
struct PlacedRef {
    pos: u32,
    backward_ref: BackwardRef,
}

/// The parsed pixel stream.
///
/// Only backward references are stored, sorted by position and non-overlapping;
/// every pixel they do not cover is a literal. This keeps memory proportional
/// to the number of references instead of the number of pixels.
#[derive(Debug, Default)]
pub(super) struct BackwardRefs {
    refs: Vec<PlacedRef>,
}

impl BackwardRefs {
    /// Appends a reference copying `len` pixels to pixel index `pos`.
    ///
    /// References must be pushed in increasing, non-overlapping order.
    pub(super) fn push(&mut self, pos: usize, len: usize, code: u32) {
        debug_assert!((1..=MAX_COPY_LENGTH).contains(&len));
        debug_assert!(self.refs.last().map_or(true, |r| {
            r.pos as usize + usize::from(r.backward_ref.len) <= pos
        }));
        self.refs.push(PlacedRef {
            pos: pos as u32,
            backward_ref: BackwardRef {
                len: len as u16,
                code,
            },
        });
    }

    /// Returns the parsed stream for the pixels `argb`, as segments of
    /// literals each followed by a backward reference.
    pub(super) fn segments<'a>(&'a self, argb: &'a [u32]) -> Segments<'a> {
        Segments {
            argb,
            refs: &self.refs,
            pos: 0,
        }
    }
}

/// The output of a parser: the parsed stream and its histogram without color
/// cache, counted while parsing so that the pixels are still in the CPU cache.
pub(super) struct Parsed {
    pub(super) refs: BackwardRefs,
    pub(super) histogram: Histogram,
}

impl Parsed {
    pub(super) fn new() -> Self {
        Self {
            refs: BackwardRefs::default(),
            histogram: Histogram::new(0),
        }
    }

    /// Records a literal pixel.
    #[inline]
    pub(super) fn literal(&mut self, argb: u32) {
        self.histogram.add_literal(argb);
    }

    /// Records a reference copying `len` pixels to pixel index `pos`, as
    /// [`BackwardRefs::push`].
    #[inline]
    pub(super) fn copy(&mut self, pos: usize, len: usize, code: u32) {
        self.refs.push(pos, len, code);
        self.histogram.add_copy(BackwardRef {
            len: len as u16,
            code,
        });
    }
}

/// A run of literal pixels followed by an optional backward reference.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Segment<'a> {
    /// Literal pixels, packed as ARGB (alpha in the most significant byte).
    pub(super) literals: &'a [u32],
    /// Reference following the literals; `None` only for the last segment.
    pub(super) backward_ref: Option<BackwardRef>,
    /// Pixels produced by `backward_ref`; empty if there is none.
    pub(super) copied: &'a [u32],
}

/// Iterator over the segments of a [`BackwardRefs`].
pub(super) struct Segments<'a> {
    argb: &'a [u32],
    refs: &'a [PlacedRef],
    pos: usize,
}

impl<'a> Iterator for Segments<'a> {
    type Item = Segment<'a>;

    #[inline]
    fn next(&mut self) -> Option<Segment<'a>> {
        if let Some((placed, rest)) = self.refs.split_first() {
            let start = placed.pos as usize;
            let end = start + usize::from(placed.backward_ref.len);
            let literals = &self.argb[self.pos..start];
            self.refs = rest;
            self.pos = end;
            Some(Segment {
                literals,
                backward_ref: Some(placed.backward_ref),
                copied: &self.argb[start..end],
            })
        } else if self.pos < self.argb.len() {
            let literals = &self.argb[self.pos..];
            self.pos = self.argb.len();
            Some(Segment {
                literals,
                backward_ref: None,
                copied: &[],
            })
        } else {
            None
        }
    }
}

/// Maps linear backward distances to distance codes for one image width.
pub(super) struct DistanceCodes {
    /// Smallest plane code for each distance, or 0 if there is none.
    plane_codes: Vec<u8>,
}

impl DistanceCodes {
    pub(super) fn new(width: usize) -> Self {
        // Same mapping as the decoder: plane code `c` is the offset
        // DISTANCE_MAP[c - 1], with distances below 1 clamped to 1.
        let distance =
            |(dx, dy): (i8, i8)| (i64::from(dx) + i64::from(dy) * width as i64).max(1) as usize;
        let max_distance = DISTANCE_MAP.iter().copied().map(distance).max().unwrap();
        let mut plane_codes = vec![0u8; max_distance + 1];
        // Visit codes in decreasing order so that the smallest code wins.
        for (index, &offset) in DISTANCE_MAP.iter().enumerate().rev() {
            plane_codes[distance(offset)] = index as u8 + 1;
        }
        Self { plane_codes }
    }

    /// Returns the cheapest distance code for `distance` (at least 1).
    #[inline]
    pub(super) fn code(&self, distance: usize) -> u32 {
        debug_assert!((1..=MAX_DISTANCE).contains(&distance));
        match self.plane_codes.get(distance) {
            Some(&code) if code != 0 => u32::from(code),
            _ => distance as u32 + NUM_PLANE_CODES,
        }
    }
}

/// Encodes the image as literals, each followed by a run of identical pixels
/// expressed as a copy from the previous pixel.
///
/// After a run reaches `MAX_COPY_LENGTH` the next pixel is always emitted as a
/// literal, even if it still matches.
pub(super) fn tokenize_runs(argb: &[u32]) -> Parsed {
    let mut parsed = Parsed::new();
    let mut i = 0;
    while i < argb.len() {
        let pixel = argb[i];
        parsed.literal(pixel);
        i += 1;

        let run = argb[i..]
            .iter()
            .take(MAX_COPY_LENGTH)
            .take_while(|&&p| p == pixel)
            .count();
        if run > 0 {
            parsed.copy(i, run, PREVIOUS_PIXEL_CODE);
            i += run;
        }
    }
    parsed
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expands the parsed stream back into pixels, resolving only
    /// previous-pixel references.
    fn expand(refs: &BackwardRefs, argb: &[u32]) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        for segment in refs.segments(argb) {
            out.extend_from_slice(segment.literals);
            if let Some(BackwardRef { len, code }) = segment.backward_ref {
                assert_eq!(code, PREVIOUS_PIXEL_CODE);
                let p = *out.last().unwrap();
                out.extend(std::iter::repeat(p).take(len.into()));
            }
        }
        out
    }

    #[test]
    fn runs_roundtrip() {
        let pixels: Vec<u32> = [1, 1, 1, 2, 3, 3, 1]
            .into_iter()
            .chain(std::iter::repeat(9).take(2 * MAX_COPY_LENGTH + 5))
            .chain([4, 5])
            .collect();
        let refs = tokenize_runs(&pixels).refs;
        assert_eq!(expand(&refs, &pixels), pixels);
    }

    #[test]
    fn run_length_limit() {
        let pixels = vec![7u32; MAX_COPY_LENGTH + 3];
        let refs = tokenize_runs(&pixels).refs;
        let segments: Vec<_> = refs.segments(&pixels).collect();
        assert_eq!(
            segments,
            [
                Segment {
                    literals: &[7],
                    backward_ref: Some(BackwardRef {
                        len: MAX_COPY_LENGTH as u16,
                        code: PREVIOUS_PIXEL_CODE
                    }),
                    copied: &[7; MAX_COPY_LENGTH],
                },
                Segment {
                    literals: &[7],
                    backward_ref: Some(BackwardRef {
                        len: 1,
                        code: PREVIOUS_PIXEL_CODE
                    }),
                    copied: &[7],
                },
            ]
        );
    }

    #[test]
    fn empty_and_single() {
        assert_eq!(tokenize_runs(&[]).refs.segments(&[]).count(), 0);
        let refs = tokenize_runs(&[5]).refs;
        let segments: Vec<_> = refs.segments(&[5]).collect();
        assert_eq!(
            segments,
            [Segment {
                literals: &[5],
                backward_ref: None,
                copied: &[],
            }]
        );
    }

    /// Decoder-side mapping from distance code to distance.
    fn code_to_distance(code: u32, width: usize) -> usize {
        if code > NUM_PLANE_CODES {
            (code - NUM_PLANE_CODES) as usize
        } else {
            let (dx, dy) = DISTANCE_MAP[code as usize - 1];
            (i64::from(dx) + i64::from(dy) * width as i64).max(1) as usize
        }
    }

    #[test]
    fn distance_codes_roundtrip() {
        for width in [1, 2, 3, 7, 8, 9, 16, 100, 16384] {
            let codes = DistanceCodes::new(width);
            let max = (10 * width + 20).min(MAX_DISTANCE);
            for distance in (1..=max).chain([MAX_DISTANCE - 1, MAX_DISTANCE]) {
                let code = codes.code(distance);
                assert_eq!(code_to_distance(code, width), distance, "width {width}");
                // No smaller code maps to the same distance.
                for smaller in 1..code.min(NUM_PLANE_CODES + 1) {
                    assert_ne!(code_to_distance(smaller, width), distance);
                }
            }
        }
    }

    #[test]
    fn distance_codes_neighbors() {
        let codes = DistanceCodes::new(100);
        assert_eq!(codes.code(100), 1); // above
        assert_eq!(codes.code(1), 2); // left
        assert_eq!(codes.code(101), 3); // above left
        assert_eq!(codes.code(99), 4); // above right
        assert_eq!(codes.code(1000), 1120); // ten rows above is not a plane code
    }
}
