use std::io::{self, Write};

use crate::{ColorType, EncodingError};
use backward_refs::{tokenize_runs, BackwardRef, BackwardRefs, Segment};
use huffman::{write_huffman_tree, write_single_entry_huffman_tree};
use meta_prefix_codes::{cluster_histograms, for_each_token, MetaPrefixParams, Token};

mod backward_refs;
mod huffman;
mod meta_prefix_codes;

struct BitWriter<W> {
    writer: W,
    buffer: u64,
    nbits: u8,
}

impl<W: Write> BitWriter<W> {
    #[inline(always)]
    fn write_bits(&mut self, bits: u64, nbits: u8) -> io::Result<()> {
        debug_assert!(nbits <= 64);

        self.buffer |= bits << self.nbits;
        self.nbits += nbits;

        if self.nbits >= 64 {
            self.write_bits_cold(bits, nbits)?;
        }
        debug_assert!(self.nbits < 64);
        Ok(())
    }

    #[inline(never)]
    fn write_bits_cold(&mut self, bits: u64, nbits: u8) -> io::Result<()> {
        self.writer.write_all(&self.buffer.to_le_bytes())?;
        self.nbits -= 64;
        self.buffer = bits.checked_shr(u32::from(nbits - self.nbits)).unwrap_or(0);
        Ok(())
    }

    /// Appends everything written to `other`, which need not end on a byte
    /// boundary.
    fn append(&mut self, other: &BitWriter<Vec<u8>>) -> io::Result<()> {
        for chunk in other.writer.chunks(7) {
            let mut bytes = [0; 8];
            bytes[..chunk.len()].copy_from_slice(chunk);
            self.write_bits(u64::from_le_bytes(bytes), chunk.len() as u8 * 8)?;
        }
        self.write_bits(other.buffer, other.nbits)
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.nbits % 8 != 0 {
            self.write_bits(0, 8 - self.nbits % 8)?;
        }
        if self.nbits > 0 {
            self.writer
                .write_all(&self.buffer.to_le_bytes()[..self.nbits as usize / 8])
                .unwrap();
            self.buffer = 0;
            self.nbits = 0;
        }
        Ok(())
    }
}

impl BitWriter<Vec<u8>> {
    const fn new() -> Self {
        Self {
            writer: Vec::new(),
            buffer: 0,
            nbits: 0,
        }
    }

    /// Number of bits written so far.
    fn bit_len(&self) -> usize {
        self.writer.len() * 8 + usize::from(self.nbits)
    }
}

/// Number of length prefix symbols, stored in the green alphabet after the 256 literals.
const NUM_LENGTH_SYMBOLS: usize = 24;
/// Size of the green alphabet (without color cache): literals plus length prefix symbols.
const NUM_GREEN_SYMBOLS: usize = 256 + NUM_LENGTH_SYMBOLS;
/// Size of the distance alphabet.
const NUM_DISTANCE_SYMBOLS: usize = 40;

/// Splits a copy length or distance code (>= 1) into its prefix symbol, the
/// number of extra bits and the value of those extra bits.
#[inline(always)]
const fn prefix_encode(value: u32) -> (u16, u8, u32) {
    if value <= 4 {
        return ((value - 1) as u16, 0, 0);
    }
    let value = value - 1;
    let highest_bit = value.ilog2();
    let second_highest_bit = (value >> (highest_bit - 1)) & 1;
    let extra_bits = highest_bit - 1;
    let symbol = 2 * highest_bit + second_highest_bit;
    (
        symbol as u16,
        extra_bits as u8,
        value & ((1 << extra_bits) - 1),
    )
}

/// Subtracts two ARGB pixels channel by channel, modulo 256.
#[inline(always)]
const fn sub_pixels(a: u32, b: u32) -> u32 {
    // SWAR subtraction: setting the top bit of each byte of `a` and clearing it
    // in `b` keeps borrows from crossing byte boundaries; the top bits are then
    // fixed up with a xor.
    const HIGH_BITS: u32 = 0x8080_8080;
    ((a | HIGH_BITS).wrapping_sub(b & !HIGH_BITS)) ^ ((a ^ !b) & HIGH_BITS)
}

/// Applies the subtract green transform to an ARGB pixel: red and blue
/// become their difference from green, modulo 256.
#[inline(always)]
const fn subtract_green(argb: u32) -> u32 {
    let green = (argb >> 8) & 0xff;
    // Adding 0x100 to each 16-bit lane before subtracting keeps borrows
    // inside the lane.
    let red_blue = ((argb & 0x00ff_00ff) + 0x0100_0100 - (green << 16 | green)) & 0x00ff_00ff;
    (argb & 0xff00_ff00) | red_blue
}

/// Symbol frequencies of the five prefix codes of one Huffman group.
struct Histogram {
    /// Green literals followed by the length prefix symbols.
    green: [u32; NUM_GREEN_SYMBOLS],
    red: [u32; 256],
    blue: [u32; 256],
    alpha: [u32; 256],
    distance: [u32; NUM_DISTANCE_SYMBOLS],
}

impl Histogram {
    const fn new() -> Self {
        Self {
            green: [0; NUM_GREEN_SYMBOLS],
            red: [0; 256],
            blue: [0; 256],
            alpha: [0; 256],
            distance: [0; NUM_DISTANCE_SYMBOLS],
        }
    }

    fn from_segments<'a>(segments: impl Iterator<Item = Segment<'a>>) -> Self {
        let mut histogram = Self::new();
        for segment in segments {
            for &argb in segment.literals {
                histogram.add_literal(argb);
            }
            if let Some(backward_ref) = segment.backward_ref {
                histogram.add_copy(backward_ref);
            }
        }
        histogram
    }

    #[inline(always)]
    fn add_literal(&mut self, argb: u32) {
        self.alpha[(argb >> 24) as usize] += 1;
        self.red[(argb >> 16) as usize & 0xff] += 1;
        self.green[(argb >> 8) as usize & 0xff] += 1;
        self.blue[argb as usize & 0xff] += 1;
    }

    #[inline(always)]
    fn add_copy(&mut self, backward_ref: BackwardRef) {
        let (length_symbol, _, _) = prefix_encode(u32::from(backward_ref.len));
        self.green[256 + length_symbol as usize] += 1;
        let (distance_symbol, _, _) = prefix_encode(backward_ref.code);
        self.distance[distance_symbol as usize] += 1;
    }

    /// Adds the counts of `other`.
    fn add(&mut self, other: &Self) {
        for (counts, other_counts) in self.alphabets_mut().into_iter().zip(other.alphabets()) {
            for (count, &other_count) in counts.iter_mut().zip(other_counts) {
                *count += other_count;
            }
        }
    }

    /// The counts of the five alphabets, in the order their codes are written.
    fn alphabets(&self) -> [&[u32]; 5] {
        [
            &self.green,
            &self.red,
            &self.blue,
            &self.alpha,
            &self.distance,
        ]
    }

    fn alphabets_mut(&mut self) -> [&mut [u32]; 5] {
        [
            &mut self.green,
            &mut self.red,
            &mut self.blue,
            &mut self.alpha,
            &mut self.distance,
        ]
    }
}

/// Code lengths and bit-reversed codes of one prefix code.
///
/// A code with at most one used symbol keeps all lengths at zero, so its
/// symbol costs no bits when written.
struct PrefixCode<const N: usize> {
    lengths: [u8; N],
    codes: [u16; N],
}

impl<const N: usize> PrefixCode<N> {
    const fn new() -> Self {
        Self {
            lengths: [0; N],
            codes: [0; N],
        }
    }

    /// Builds the code from `frequencies` and writes its tree to the bitstream.
    fn write_tree<W: Write>(
        &mut self,
        w: &mut BitWriter<W>,
        frequencies: &[u32; N],
    ) -> io::Result<()> {
        write_huffman_tree(w, frequencies, &mut self.lengths, &mut self.codes)
    }

    /// Returns the code of `symbol` and its length in bits.
    #[inline(always)]
    fn get(&self, symbol: usize) -> (u64, u8) {
        (u64::from(self.codes[symbol]), self.lengths[symbol])
    }
}

/// The five prefix codes of one group.
struct PrefixCodes {
    green: PrefixCode<NUM_GREEN_SYMBOLS>,
    red: PrefixCode<256>,
    blue: PrefixCode<256>,
    alpha: PrefixCode<256>,
    distance: PrefixCode<NUM_DISTANCE_SYMBOLS>,
}

impl PrefixCodes {
    /// Builds the codes from `histogram` and writes them to the bitstream.
    fn write<W: Write>(w: &mut BitWriter<W>, histogram: &Histogram) -> io::Result<Self> {
        let mut codes = Self {
            green: PrefixCode::new(),
            red: PrefixCode::new(),
            blue: PrefixCode::new(),
            alpha: PrefixCode::new(),
            distance: PrefixCode::new(),
        };
        // Channels that are constant (red and blue of gray images, alpha of
        // opaque ones) have a single symbol, which is written as a zero-cost
        // simple code.
        codes.green.write_tree(w, &histogram.green)?;
        codes.red.write_tree(w, &histogram.red)?;
        codes.blue.write_tree(w, &histogram.blue)?;
        codes.alpha.write_tree(w, &histogram.alpha)?;
        codes.distance.write_tree(w, &histogram.distance)?;
        Ok(codes)
    }

    #[inline(always)]
    fn write_token<W: Write>(&self, w: &mut BitWriter<W>, token: Token) -> io::Result<()> {
        match token {
            Token::Literal(argb) => {
                // The four channel codes are at most 15 bits each, so they fit
                // in one write.
                let (green_code, green_len) = self.green.get((argb >> 8) as usize & 0xff);
                let (red_code, red_len) = self.red.get((argb >> 16) as usize & 0xff);
                let (blue_code, blue_len) = self.blue.get(argb as usize & 0xff);
                let (alpha_code, alpha_len) = self.alpha.get((argb >> 24) as usize);

                let code = green_code
                    | (red_code << green_len)
                    | (blue_code << (green_len + red_len))
                    | (alpha_code << (green_len + red_len + blue_len));
                w.write_bits(code, green_len + red_len + blue_len + alpha_len)
            }
            Token::Copy(backward_ref) => {
                let (symbol, extra_bits, extra_value) = prefix_encode(u32::from(backward_ref.len));
                let (symbol_code, symbol_len) = self.green.get(256 + symbol as usize);
                w.write_bits(symbol_code, symbol_len)?;
                w.write_bits(u64::from(extra_value), extra_bits)?;

                let (symbol, extra_bits, extra_value) = prefix_encode(backward_ref.code);
                let (symbol_code, symbol_len) = self.distance.get(symbol as usize);
                w.write_bits(symbol_code, symbol_len)?;
                w.write_bits(u64::from(extra_value), extra_bits)
            }
        }
    }
}

/// Writes the prefix codes and the pixel stream of an entropy-coded image,
/// which follow its color cache and meta prefix code fields.
fn write_pixels<W: Write>(w: &mut BitWriter<W>, argb: &[u32]) -> io::Result<()> {
    let refs = tokenize_runs(argb);
    let histogram = Histogram::from_segments(refs.segments(argb));
    let codes = PrefixCodes::write(w, &histogram)?;
    // The position of the symbols only matters with meta prefix codes.
    for_each_token(&refs, argb, usize::MAX, |_, _, token| {
        codes.write_token(w, token)
    })
}

/// Writes the main image from its meta prefix code field on, with a single
/// group of prefix codes.
fn write_single_group<W: Write>(
    w: &mut BitWriter<W>,
    argb: &[u32],
    refs: &BackwardRefs,
) -> io::Result<()> {
    w.write_bits(0x0, 1)?; // no meta prefix codes
    let histogram = Histogram::from_segments(refs.segments(argb));
    let codes = PrefixCodes::write(w, &histogram)?;
    // The position of the symbols only matters with meta prefix codes.
    for_each_token(refs, argb, usize::MAX, |_, _, token| {
        codes.write_token(w, token)
    })
}

/// Writes the main image from its meta prefix code field on: with a single
/// group of prefix codes, or with meta prefix codes if `params` allows them
/// and they make the image smaller.
fn write_main_image<W: Write>(
    w: &mut BitWriter<W>,
    argb: &[u32],
    width: usize,
    refs: &BackwardRefs,
    params: Option<MetaPrefixParams>,
) -> io::Result<()> {
    let Some(params) = params else {
        return write_single_group(w, argb, refs);
    };
    let clusters = cluster_histograms(refs, argb, width, params);
    if clusters.histograms.len() == 1 {
        return write_single_group(w, argb, refs);
    }

    let mut grouped = BitWriter::new();
    grouped.write_bits(0x1, 1)?; // meta prefix codes
    grouped.write_bits(u64::from(clusters.bits - 2), 3)?;
    // The entropy image stores the group of each block in red (high byte) and
    // green (low byte); the other channels are left at zero.
    let entropy_image: Vec<u32> = clusters
        .block_groups
        .iter()
        .map(|&group| u32::from(group) << 8)
        .collect();
    grouped.write_bits(0x0, 1)?; // no color cache
    write_pixels(&mut grouped, &entropy_image)?;
    let codes = clusters
        .histograms
        .iter()
        .map(|histogram| PrefixCodes::write(&mut grouped, histogram))
        .collect::<io::Result<Vec<_>>>()?;
    let (bits, blocks_x) = (clusters.bits, clusters.blocks_x);
    for_each_token(refs, argb, width, |x, y, token| {
        let group = clusters.block_groups[(y >> bits) * blocks_x + (x >> bits)];
        codes[usize::from(group)].write_token(&mut grouped, token)
    })?;

    let mut single = BitWriter::new();
    write_single_group(&mut single, argb, refs)?;
    w.append(if grouped.bit_len() < single.bit_len() {
        &grouped
    } else {
        &single
    })
}

/// Allows fine-tuning some encoder parameters.
///
/// Pass to [`WebPEncoder::set_params()`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct EncoderParams {
    /// Use a predictor transform. Enabled by default.
    pub use_predictor_transform: bool,
    /// Use the lossy encoding to encode the image using the VP8 compression format.
    pub use_lossy: bool,
    /// A quality value for the lossy encoding that must be between 0 and 100. Defaults to 95.
    pub lossy_quality: u8,
    /// How hard the lossless encoding works to make the output smaller, from
    /// 0 (fastest) to 9 (smallest output). Defaults to 5.
    ///
    /// Higher values never change how the image decodes, only the encoding
    /// time and the output size.
    pub lossless_effort: u8,
}

/// Highest value of [`EncoderParams::lossless_effort`].
const MAX_LOSSLESS_EFFORT: u8 = 9;

/// The encoder settings of one value of [`EncoderParams::lossless_effort`].
///
/// | effort | meta prefix codes: block size | most blocks | refinements |
/// |--------|-------------------------------|-------------|-------------|
/// | 0      | none                          |             |             |
/// | 1      | 64                            | 2048        | 0           |
/// | 2      | 32                            | 2048        | 0           |
/// | 3, 4   | 32                            | 2048        | 2           |
/// | 5, 6   | 16                            | 2048        | 2           |
/// | 7, 8   | 16                            | 8192        | 2           |
/// | 9      | 8                             | 8192        | 2           |
///
/// Images with more blocks than the most allowed use larger blocks. Smaller
/// blocks follow the image more closely, at the cost of clustering more
/// histograms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Effort {
    /// How to look for meta prefix codes; `None` for a single group of
    /// prefix codes.
    meta_prefix_codes: Option<MetaPrefixParams>,
}

impl Effort {
    /// # Panics
    ///
    /// Panics if `lossless_effort` is above [`MAX_LOSSLESS_EFFORT`].
    fn new(lossless_effort: u8) -> Self {
        assert!(
            lossless_effort <= MAX_LOSSLESS_EFFORT,
            "lossless effort must be between 0 and {MAX_LOSSLESS_EFFORT}"
        );
        let meta = |block_bits, max_blocks, refinements| {
            Some(MetaPrefixParams {
                block_bits,
                max_blocks,
                refinements,
                max_groups: 256,
            })
        };
        let meta_prefix_codes = match lossless_effort {
            0 => None,
            1 => meta(6, 2048, 0),
            2 => meta(5, 2048, 0),
            3 | 4 => meta(5, 2048, 2),
            5 | 6 => meta(4, 2048, 2),
            7 | 8 => meta(4, 8192, 2),
            _ => meta(3, 8192, 2),
        };
        Self { meta_prefix_codes }
    }
}

impl Default for EncoderParams {
    fn default() -> Self {
        Self {
            use_predictor_transform: true,
            use_lossy: false,
            lossy_quality: 95,
            lossless_effort: 5,
        }
    }
}

/// Encode image data losslessly with the indicated color type.
///
/// # Panics
///
/// Panics if the image data is not of the indicated dimensions, or if
/// `params.lossless_effort` is above 9.
pub(crate) fn encode_frame_lossless<W: Write>(
    writer: W,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    params: EncoderParams,
    implicit_dimensions: bool,
) -> Result<(), EncodingError> {
    let w = &mut BitWriter {
        writer,
        buffer: 0,
        nbits: 0,
    };

    let (is_alpha, bytes_per_pixel) = match color {
        ColorType::L8 => (false, 1),
        ColorType::La8 => (true, 2),
        ColorType::Rgb8 => (false, 3),
        ColorType::Rgba8 => (true, 4),
    };

    assert_eq!(
        (u64::from(width) * u64::from(height)).saturating_mul(bytes_per_pixel),
        data.len() as u64
    );
    let effort = Effort::new(params.lossless_effort);

    if width == 0 || width > 16384 || height == 0 || height > 16384 {
        return Err(EncodingError::InvalidDimensions);
    }

    if !implicit_dimensions {
        w.write_bits(0x2f, 8)?; // signature
        w.write_bits(u64::from(width) - 1, 14)?;
        w.write_bits(u64::from(height) - 1, 14)?;

        w.write_bits(u64::from(is_alpha), 1)?; // alpha used
        w.write_bits(0x0, 3)?; // version
    }
    // subtract green transform
    w.write_bits(0b101, 3)?;

    // predictor transform
    if params.use_predictor_transform {
        w.write_bits(0b111001, 6)?;
        w.write_bits(0x0, 1)?; // no color cache
        write_single_entry_huffman_tree(w, 2)?;
        for _ in 0..4 {
            write_single_entry_huffman_tree(w, 0)?;
        }
    }

    // transforms done
    w.write_bits(0x0, 1)?;

    // color cache
    w.write_bits(0x0, 1)?;

    // expand to ARGB (alpha in the most significant byte)
    let mut argb: Vec<u32> = match color {
        ColorType::L8 => data
            .iter()
            .map(|&l| u32::from_be_bytes([255, l, l, l]))
            .collect(),
        ColorType::La8 => data
            .chunks_exact(2)
            .map(|p| u32::from_be_bytes([p[1], p[0], p[0], p[0]]))
            .collect(),
        ColorType::Rgb8 => data
            .chunks_exact(3)
            .map(|p| u32::from_be_bytes([255, p[0], p[1], p[2]]))
            .collect(),
        ColorType::Rgba8 => data
            .chunks_exact(4)
            .map(|p| u32::from_be_bytes([p[3], p[0], p[1], p[2]]))
            .collect(),
    };

    // compute subtract green transform
    for pixel in &mut argb {
        *pixel = subtract_green(*pixel);
    }

    // compute predictor transform
    if params.use_predictor_transform {
        let width = width as usize;
        for y in (1..height as usize).rev() {
            let (prev, current) = argb[(y - 1) * width..][..width * 2].split_at_mut(width);
            for (c, &p) in current.iter_mut().zip(prev.iter()) {
                *c = sub_pixels(*c, p);
            }
        }
        for i in (1..width).rev() {
            argb[i] = sub_pixels(argb[i], argb[i - 1]);
        }
        argb[0] = sub_pixels(argb[0], 0xff00_0000);
    }

    // parse into literals and backward references
    let refs = tokenize_runs(&argb);
    write_main_image(w, &argb, width as usize, &refs, effort.meta_prefix_codes)?;

    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random ARGB values, including the edge bytes 0x00,
    /// 0x7f, 0x80 and 0xff in every channel.
    fn sample_pixels() -> impl Iterator<Item = u32> {
        let edges = [0x00, 0x01, 0x7f, 0x80, 0x81, 0xfe, 0xff];
        let edge_pixels = edges.into_iter().flat_map(move |a| {
            edges
                .into_iter()
                .map(move |b| u32::from_le_bytes([a, b, a ^ b, b.wrapping_sub(a)]))
        });
        let mut state = 0x1234_5678u32;
        let random_pixels = std::iter::repeat_with(move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        })
        .take(2000);
        edge_pixels.chain(random_pixels)
    }

    fn encode_with_effort(lossless_effort: u8) -> Vec<u8> {
        let params = EncoderParams {
            lossless_effort,
            ..EncoderParams::default()
        };
        let data: Vec<u8> = (0..=255).collect();
        let mut out = Vec::new();
        encode_frame_lossless(&mut out, &data, 16, 16, ColorType::L8, params, false).unwrap();
        out
    }

    #[test]
    fn every_lossless_effort_is_accepted() {
        for effort in 0..=MAX_LOSSLESS_EFFORT {
            assert!(!encode_with_effort(effort).is_empty());
        }
    }

    #[test]
    #[should_panic(expected = "lossless effort")]
    fn lossless_effort_above_the_maximum_panics() {
        encode_with_effort(MAX_LOSSLESS_EFFORT + 1);
    }

    #[test]
    fn effort_settings_grow_with_effort() {
        let settings: Vec<Option<MetaPrefixParams>> = (0..=MAX_LOSSLESS_EFFORT)
            .map(|effort| Effort::new(effort).meta_prefix_codes)
            .collect();
        assert_eq!(settings[0], None);
        for pair in settings[1..].windows(2) {
            let (a, b) = (pair[0].unwrap(), pair[1].unwrap());
            assert!(a.block_bits >= b.block_bits, "{pair:?}");
            assert!(a.max_blocks <= b.max_blocks, "{pair:?}");
            assert!(a.refinements <= b.refinements, "{pair:?}");
        }
    }

    #[test]
    fn append_keeps_unaligned_bits() {
        let mut next = 0x1234_5678u32;
        let mut random = move || {
            next ^= next << 13;
            next ^= next >> 17;
            next ^= next << 5;
            next
        };
        // Writes of random lengths, to two writers split at a random point.
        let writes: Vec<(u64, u8)> = (0..300)
            .map(|_| {
                let nbits = (random() % 33) as u8;
                (u64::from(random()) & ((1 << nbits) - 1), nbits)
            })
            .collect();
        for split in [0, 1, 17, 150, 300] {
            let mut whole = BitWriter::new();
            let (mut first, mut second) = (BitWriter::new(), BitWriter::new());
            for (i, &(bits, nbits)) in writes.iter().enumerate() {
                whole.write_bits(bits, nbits).unwrap();
                let part = if i < split { &mut first } else { &mut second };
                part.write_bits(bits, nbits).unwrap();
            }
            first.append(&second).unwrap();
            assert_eq!(first.bit_len(), whole.bit_len());
            first.flush().unwrap();
            whole.flush().unwrap();
            assert_eq!(first.writer, whole.writer, "split at {split}");
        }
    }

    /// An image whose top half is noise in green only and whose bottom half
    /// is noise in red and blue only.
    fn two_halves(width: u32, height: u32) -> Vec<u8> {
        let mut state = 0x9e37_79b9u32;
        (0..width * height)
            .flat_map(|pos| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let [a, b, c, _] = state.to_le_bytes();
                if pos < width * height / 2 {
                    [0, a, 0, 255]
                } else {
                    [b, 0, c, 255]
                }
            })
            .collect()
    }

    #[test]
    fn meta_prefix_codes_shrink_mixed_images() {
        let (width, height) = (96, 64);
        let rgba = two_halves(width, height);
        let argb: Vec<u32> = rgba
            .chunks_exact(4)
            .map(|p| u32::from_be_bytes([p[3], p[0], p[1], p[2]]))
            .collect();
        let refs = tokenize_runs(&argb);
        let params = Effort::new(EncoderParams::default().lossless_effort).meta_prefix_codes;
        let mut grouped = BitWriter::new();
        write_main_image(&mut grouped, &argb, width as usize, &refs, params).unwrap();
        let mut single = BitWriter::new();
        write_single_group(&mut single, &argb, &refs).unwrap();
        assert!(grouped.bit_len() < single.bit_len());
    }

    #[test]
    fn meta_prefix_codes_roundtrip() {
        for (width, height) in [(96, 64), (1, 200), (200, 1), (37, 41)] {
            let rgba = two_halves(width, height);
            for lossless_effort in 0..=MAX_LOSSLESS_EFFORT {
                for use_predictor_transform in [false, true] {
                    let mut webp = Vec::new();
                    let mut encoder = crate::WebPEncoder::new(&mut webp);
                    encoder.set_params(EncoderParams {
                        lossless_effort,
                        use_predictor_transform,
                        ..EncoderParams::default()
                    });
                    encoder
                        .encode(&rgba, width, height, ColorType::Rgba8)
                        .unwrap();

                    let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(webp)).unwrap();
                    let mut decoded = vec![0; decoder.output_buffer_size().unwrap()];
                    decoder.read_image(&mut decoded).unwrap();
                    assert_eq!(decoded, rgba, "{width}x{height}, effort {lossless_effort}");
                }
            }
        }
    }

    #[test]
    fn sub_pixels_matches_bytewise() {
        let pixels: Vec<u32> = sample_pixels().collect();
        for &a in &pixels {
            for &b in &pixels[..100] {
                let expected = u32::from_le_bytes(std::array::from_fn(|i| {
                    a.to_le_bytes()[i].wrapping_sub(b.to_le_bytes()[i])
                }));
                assert_eq!(sub_pixels(a, b), expected, "{a:08x} - {b:08x}");
            }
        }
    }

    #[test]
    fn subtract_green_matches_bytewise() {
        for argb in sample_pixels() {
            let [a, r, g, b] = argb.to_be_bytes();
            let expected = u32::from_be_bytes([a, r.wrapping_sub(g), g, b.wrapping_sub(g)]);
            assert_eq!(subtract_green(argb), expected, "{argb:08x}");
        }
    }

    /// Inverse of `prefix_encode`, as specified for the decoder.
    fn prefix_decode(symbol: u16, extra_value: u32) -> u32 {
        if symbol < 4 {
            return u32::from(symbol) + 1;
        }
        let extra_bits = (u32::from(symbol) - 2) >> 1;
        let offset = (2 + (u32::from(symbol) & 1)) << extra_bits;
        offset + extra_value + 1
    }

    #[test]
    fn prefix_encode_roundtrip() {
        // Covers every copy length and every value the 40 distance symbols can
        // represent (the largest is 1 << 20).
        let max_distance_code = 1 << 20;
        for value in 1..=max_distance_code {
            let (symbol, extra_bits, extra_value) = prefix_encode(value);
            assert!((symbol as usize) < NUM_DISTANCE_SYMBOLS);
            assert!(extra_value < 1 << extra_bits);
            assert_eq!(
                extra_bits as u32,
                if symbol < 4 {
                    0
                } else {
                    (u32::from(symbol) - 2) >> 1
                }
            );
            assert_eq!(prefix_decode(symbol, extra_value), value);
            if value <= 4096 {
                assert!((symbol as usize) < NUM_LENGTH_SYMBOLS);
            }
        }
    }
}
