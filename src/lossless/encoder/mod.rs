use std::io::{self, Write};

use crate::{ColorType, EncodingError};
use backward_refs::{tokenize_runs, BackwardRef, BackwardRefs, Parsed};
use color_cache::{for_each_symbol, histograms_for_cache_sizes, visit_symbols, Symbol};
use color_indexing::Palette;
use cross_color::{apply_cross_color_transform, Multipliers};
use huffman::{huffman_cost, write_huffman_tree};
use lz77::parse_lz77;
use predictor::apply_predictor_transform;

mod backward_refs;
mod color_cache;
mod color_indexing;
mod cross_color;
mod entropy;
mod huffman;
mod lz77;
mod predictor;

/// Size of the blocks of the predictor transform, in bits: each block of
/// `1 << PREDICTOR_BITS` by `1 << PREDICTOR_BITS` pixels has its own predictor.
///
/// Measured on the test images, with `CROSS_COLOR_BITS` at 3: 2 is about 0.3%
/// smaller than 3 and 0.7% smaller than 4, for about 5% more encoding time
/// per step.
const PREDICTOR_BITS: u8 = 2;
/// Size of the blocks of the color transform, in bits.
///
/// Measured on the test images: 3 is about 0.2% smaller than 2, 1.4% smaller
/// than 4 and 2.5% smaller than 5.
const CROSS_COLOR_BITS: u8 = 3;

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

/// Size of the green alphabet for a color cache of `cache_bits` bits (0 for none).
const fn green_alphabet_size(cache_bits: u8) -> usize {
    if cache_bits == 0 {
        NUM_GREEN_SYMBOLS
    } else {
        NUM_GREEN_SYMBOLS + (1 << cache_bits)
    }
}

/// Symbol frequencies of the five prefix codes of one Huffman group.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Histogram {
    /// Green literals, then length prefix symbols, then color cache indices.
    green: Vec<u32>,
    red: [u32; 256],
    blue: [u32; 256],
    alpha: [u32; 256],
    distance: [u32; NUM_DISTANCE_SYMBOLS],
    /// Number of extra bits written after length and distance symbols.
    extra_bits: u64,
}

impl Histogram {
    fn new(cache_bits: u8) -> Self {
        Self {
            green: vec![0; green_alphabet_size(cache_bits)],
            red: [0; 256],
            blue: [0; 256],
            alpha: [0; 256],
            distance: [0; NUM_DISTANCE_SYMBOLS],
            extra_bits: 0,
        }
    }

    /// Counts the symbols of `refs` coded with a color cache of `cache_bits` bits.
    fn from_refs(refs: &BackwardRefs, argb: &[u32], cache_bits: u8) -> Self {
        let mut histogram = Self::new(cache_bits);
        visit_symbols(refs, argb, cache_bits, |symbol| histogram.add(symbol));
        histogram
    }

    /// Returns a copy with the green alphabet sized for `cache_bits`; cache
    /// index counts are reset.
    fn with_cache_bits(&self, cache_bits: u8) -> Self {
        let mut histogram = self.clone();
        histogram.green.truncate(NUM_GREEN_SYMBOLS);
        histogram.green.resize(green_alphabet_size(cache_bits), 0);
        histogram
    }

    #[inline]
    fn add(&mut self, symbol: Symbol) {
        match symbol {
            Symbol::Literal(argb) => self.add_literal(argb),
            Symbol::CacheIndex(index) => self.green[NUM_GREEN_SYMBOLS + index] += 1,
            Symbol::Copy(backward_ref) => self.add_copy(backward_ref),
        }
    }

    #[inline]
    fn add_literal(&mut self, argb: u32) {
        self.alpha[(argb >> 24) as usize] += 1;
        self.red[(argb >> 16) as usize & 0xff] += 1;
        self.green[(argb >> 8) as usize & 0xff] += 1;
        self.blue[argb as usize & 0xff] += 1;
    }

    #[inline]
    fn add_copy(&mut self, BackwardRef { len, code }: BackwardRef) {
        let (length_symbol, length_extra_bits, _) = prefix_encode(u32::from(len));
        self.green[256 + length_symbol as usize] += 1;
        let (distance_symbol, distance_extra_bits, _) = prefix_encode(code);
        self.distance[distance_symbol as usize] += 1;
        self.extra_bits += u64::from(length_extra_bits) + u64::from(distance_extra_bits);
    }

    /// Exact size in bits of the five prefix codes and of the symbols and extra
    /// bits they encode.
    fn cost(&self) -> u64 {
        huffman_cost(&self.green)
            + huffman_cost(&self.red)
            + huffman_cost(&self.blue)
            + huffman_cost(&self.alpha)
            + huffman_cost(&self.distance)
            + self.extra_bits
    }
}

/// Code lengths and bit-reversed codes of one prefix code.
///
/// A code with at most one used symbol keeps all lengths at zero, so its
/// symbol costs no bits when written.
struct PrefixCode {
    lengths: Vec<u8>,
    codes: Vec<u16>,
}

impl PrefixCode {
    /// Builds the code from `frequencies` and writes its tree to the bitstream.
    fn write<W: Write>(w: &mut BitWriter<W>, frequencies: &[u32]) -> io::Result<Self> {
        let mut code = Self {
            lengths: vec![0; frequencies.len()],
            codes: vec![0; frequencies.len()],
        };
        write_huffman_tree(w, frequencies, &mut code.lengths, &mut code.codes)?;
        Ok(code)
    }

    /// Returns the code of `symbol` and its length in bits.
    #[inline(always)]
    fn get(&self, symbol: usize) -> (u64, u8) {
        (u64::from(self.codes[symbol]), self.lengths[symbol])
    }
}

/// The five prefix codes of one Huffman group.
struct PrefixCodes {
    green: PrefixCode,
    red: PrefixCode,
    blue: PrefixCode,
    alpha: PrefixCode,
    distance: PrefixCode,
}

impl PrefixCodes {
    /// Builds the codes for `histogram` and writes them to the bitstream.
    fn write<W: Write>(w: &mut BitWriter<W>, histogram: &Histogram) -> io::Result<Self> {
        // Channels that are constant (red and blue of gray images, alpha of
        // opaque ones) have a single symbol, written as a zero-cost simple code.
        Ok(Self {
            green: PrefixCode::write(w, &histogram.green)?,
            red: PrefixCode::write(w, &histogram.red)?,
            blue: PrefixCode::write(w, &histogram.blue)?,
            alpha: PrefixCode::write(w, &histogram.alpha)?,
            distance: PrefixCode::write(w, &histogram.distance)?,
        })
    }

    #[inline]
    fn write_symbol<W: Write>(&self, w: &mut BitWriter<W>, symbol: Symbol) -> io::Result<()> {
        match symbol {
            Symbol::Literal(argb) => {
                // The four channel codes are at most 15 bits each, so they fit in one write.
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
            Symbol::CacheIndex(index) => {
                let (code, len) = self.green.get(NUM_GREEN_SYMBOLS + index);
                w.write_bits(code, len)
            }
            Symbol::Copy(BackwardRef { len, code }) => {
                let (symbol, extra_bits, extra_value) = prefix_encode(u32::from(len));
                let (symbol_code, symbol_len) = self.green.get(256 + symbol as usize);
                w.write_bits(symbol_code, symbol_len)?;
                w.write_bits(u64::from(extra_value), extra_bits)?;

                let (symbol, extra_bits, extra_value) = prefix_encode(code);
                let (symbol_code, symbol_len) = self.distance.get(symbol as usize);
                w.write_bits(symbol_code, symbol_len)?;
                w.write_bits(u64::from(extra_value), extra_bits)
            }
        }
    }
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
}

impl Default for EncoderParams {
    fn default() -> Self {
        Self {
            use_predictor_transform: true,
            use_lossy: false,
            lossy_quality: 95,
        }
    }
}

/// Encode image data losslessly with the indicated color type.
///
/// # Panics
///
/// Panics if the image data is not of the indicated dimensions.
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
    // expand to ARGB (alpha in the most significant byte)
    let argb: Vec<u32> = match color {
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
    let width = width as usize;

    let spatial = Transforms::Spatial {
        predictor: params.use_predictor_transform,
    };
    match Palette::new(&argb).filter(Palette::is_worth_trying) {
        None => write_image(w, argb, width, spatial)?,
        Some(palette) => {
            // Color indexing usually wins, but not always: for example on
            // smooth gradients with many shades the predictor can do better.
            // Encode both and keep the smaller.
            let encode = |argb: Vec<u32>, transforms: Transforms<'_>| -> io::Result<Vec<u8>> {
                let mut body = BitWriter {
                    writer: Vec::new(),
                    buffer: 0,
                    nbits: 0,
                };
                write_image(&mut body, argb, width, transforms)?;
                body.flush()?;
                Ok(body.writer)
            };
            let spatial = encode(argb.clone(), spatial)?;
            let indexed = encode(argb, Transforms::ColorIndexing(&palette))?;
            let body = if indexed.len() <= spatial.len() {
                indexed
            } else {
                spatial
            };
            // The header is 40 bits, or empty with implicit dimensions, so the
            // body starts on a byte boundary.
            debug_assert_eq!(w.nbits % 8, 0);
            w.flush()?;
            w.writer.write_all(&body)?;
        }
    }

    w.flush()?;
    Ok(())
}

/// The transforms applied to an image before entropy coding.
enum Transforms<'a> {
    /// Color indexing with this palette.
    ColorIndexing(&'a Palette),
    /// Subtract green, then optionally a predictor transform, then a color
    /// transform.
    Spatial { predictor: bool },
}

/// Writes the transforms and the entropy-coded pixels of the ARGB image `argb`,
/// `width` pixels wide, after the image header.
fn write_image<W: Write>(
    w: &mut BitWriter<W>,
    mut argb: Vec<u32>,
    mut width: usize,
    transforms: Transforms<'_>,
) -> io::Result<()> {
    match transforms {
        Transforms::ColorIndexing(palette) => {
            // color indexing transform
            w.write_bits(0b111, 3)?;
            w.write_bits(palette.len() as u64 - 1, 8)?;
            // The color table is an image of its own, one row high.
            write_entropy_coded_image(w, &palette.delta_coded(), palette.len(), false)?;

            argb = palette.index(&argb, width);
            width = palette.packed_width(width);
        }
        Transforms::Spatial { predictor } => {
            // Transforms are written in the order the encoder applies them;
            // the decoder undoes them in reverse.

            // subtract green transform
            w.write_bits(0b101, 3)?;
            for pixel in &mut argb {
                *pixel = subtract_green(*pixel);
            }

            // predictor transform
            if predictor {
                let modes = apply_predictor_transform(&mut argb, width, PREDICTOR_BITS);
                w.write_bits(0b001, 3)?;
                w.write_bits(u64::from(PREDICTOR_BITS - 2), 3)?;
                let modes_width = width.div_ceil(1 << PREDICTOR_BITS);
                write_entropy_coded_image(w, &modes, modes_width, false)?;
            }

            // color transform, applied to the residuals of the predictor
            let multipliers = apply_cross_color_transform(&mut argb, width, CROSS_COLOR_BITS);
            // Blocks without multipliers are left unchanged: if none has any,
            // the transform is omitted.
            if multipliers.iter().any(|&m| m != Multipliers::default()) {
                w.write_bits(0b011, 3)?;
                w.write_bits(u64::from(CROSS_COLOR_BITS - 2), 3)?;
                let multipliers: Vec<u32> =
                    multipliers.into_iter().map(Multipliers::to_argb).collect();
                let multipliers_width = width.div_ceil(1 << CROSS_COLOR_BITS);
                write_entropy_coded_image(w, &multipliers, multipliers_width, false)?;
            }
        }
    }

    // transforms done
    w.write_bits(0x0, 1)?;

    write_entropy_coded_image(w, &argb, width, true)
}

/// Writes an entropy-coded image: its color cache size, the (absent) meta
/// prefix codes if it is the main image, its prefix codes and its pixels.
/// `width` is the width of `argb`, which plane distance codes depend on.
fn write_entropy_coded_image<W: Write>(
    w: &mut BitWriter<W>,
    argb: &[u32],
    width: usize,
    is_main_image: bool,
) -> io::Result<()> {
    // Parse into literals and backward references with each strategy and keep
    // the one that encodes smallest. Like libwebp, compare them without color
    // cache, then pick the best cache size for the winner only.
    let Parsed {
        refs,
        histogram: histogram_without_cache,
    } = [tokenize_runs(argb), parse_lz77(argb, width)]
        .into_iter()
        .min_by_key(|parsed| parsed.histogram.cost())
        .unwrap();
    let mut histograms = histograms_for_cache_sizes(&refs, argb, &histogram_without_cache);
    let cache_bits = histograms
        .iter()
        .enumerate()
        .map(|(bits, histogram)| {
            // Enabling the cache also costs its 4-bit size in the header.
            let header_bits = if bits > 0 { 4 } else { 0 };
            (bits, histogram.cost() + header_bits)
        })
        .min_by_key(|&(_, cost)| cost)
        .unwrap()
        .0;
    let histogram = histograms.swap_remove(cache_bits);
    debug_assert!(histogram == Histogram::from_refs(&refs, argb, cache_bits as u8));
    let cache_bits = cache_bits as u8;

    // color cache
    if cache_bits > 0 {
        w.write_bits(1, 1)?;
        w.write_bits(u64::from(cache_bits), 4)?;
    } else {
        w.write_bits(0, 1)?;
    }

    // meta-huffman codes
    if is_main_image {
        w.write_bits(0x0, 1)?;
    }

    // compute and write huffman codes
    let codes = PrefixCodes::write(w, &histogram)?;

    // write image data
    for_each_symbol(&refs, argb, cache_bits, |symbol| {
        codes.write_symbol(w, symbol)
    })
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
