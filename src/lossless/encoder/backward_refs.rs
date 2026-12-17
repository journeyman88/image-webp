//! Parsing of the pixel stream into literals and backward references.
//!
//! The parser makes every decision about how the image is represented; the
//! entropy coding stage only counts and writes the resulting stream.

/// Maximum length of a single backward reference.
pub(super) const MAX_COPY_LENGTH: usize = 4096;

/// Distance code of the pixel immediately to the left, i.e. plane code (1, 0).
pub(super) const PREVIOUS_PIXEL_CODE: u32 = 2;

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
    fn push(&mut self, pos: usize, len: usize, code: u32) {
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

/// A run of literal pixels followed by an optional backward reference.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Segment<'a> {
    /// Literal pixels, packed as ARGB (alpha in the most significant byte).
    pub(super) literals: &'a [u32],
    /// Reference following the literals; `None` only for the last segment.
    pub(super) backward_ref: Option<BackwardRef>,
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
            let literals = &self.argb[self.pos..start];
            self.refs = rest;
            self.pos = start + usize::from(placed.backward_ref.len);
            Some(Segment {
                literals,
                backward_ref: Some(placed.backward_ref),
            })
        } else if self.pos < self.argb.len() {
            let literals = &self.argb[self.pos..];
            self.pos = self.argb.len();
            Some(Segment {
                literals,
                backward_ref: None,
            })
        } else {
            None
        }
    }
}

/// Encodes the image as literals, each followed by a run of identical pixels
/// expressed as a copy from the previous pixel.
///
/// After a run reaches `MAX_COPY_LENGTH` the next pixel is always emitted as a
/// literal, even if it still matches.
pub(super) fn tokenize_runs(argb: &[u32]) -> BackwardRefs {
    let mut refs = BackwardRefs::default();
    let mut i = 0;
    while i < argb.len() {
        let pixel = argb[i];
        i += 1;

        let run = argb[i..]
            .iter()
            .take(MAX_COPY_LENGTH)
            .take_while(|&&p| p == pixel)
            .count();
        if run > 0 {
            refs.push(i, run, PREVIOUS_PIXEL_CODE);
            i += run;
        }
    }
    refs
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
        let refs = tokenize_runs(&pixels);
        assert_eq!(expand(&refs, &pixels), pixels);
    }

    #[test]
    fn run_length_limit() {
        let pixels = vec![7u32; MAX_COPY_LENGTH + 3];
        let refs = tokenize_runs(&pixels);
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
                },
                Segment {
                    literals: &[7],
                    backward_ref: Some(BackwardRef {
                        len: 1,
                        code: PREVIOUS_PIXEL_CODE
                    }),
                },
            ]
        );
    }

    #[test]
    fn empty_and_single() {
        assert_eq!(tokenize_runs(&[]).segments(&[]).count(), 0);
        let refs = tokenize_runs(&[5]);
        let segments: Vec<_> = refs.segments(&[5]).collect();
        assert_eq!(
            segments,
            [Segment {
                literals: &[5],
                backward_ref: None
            }]
        );
    }
}
