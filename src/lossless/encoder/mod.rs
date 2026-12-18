use std::io::{self, Write};

use crate::{ColorType, EncodingError};
use backward_refs::{tokenize_runs, BackwardRef, BackwardRefs, Parsed};
use color_cache::{
    for_each_symbol, histograms_for_cache_sizes, visit_symbols, Symbol, MAX_CACHE_BITS,
};
use color_indexing::{Palette, MAX_PALETTE_SIZE};
use cross_color::{apply_cross_color_transform, Multipliers};
use huffman::{huffman_cost, write_huffman_tree};
use lz77::{parse_lz77, Lz77Params};
use meta_prefix_codes::{cluster_histograms, for_each_placed_symbol, MetaPrefixParams};
use predictor::{apply_predictor_transform, ALL_MODES, COMMON_MODES, TOP_MODE};

mod backward_refs;
mod color_cache;
mod color_indexing;
mod cross_color;
mod entropy;
mod huffman;
mod lz77;
mod meta_prefix_codes;
mod predictor;

/// Size of the blocks of the predictor transform, in bits: each block of
/// `1 << PREDICTOR_BITS` by `1 << PREDICTOR_BITS` pixels has its own predictor.
///
/// Measured on the test images, with `CROSS_COLOR_BITS` at 3: 2 is about 0.3%
/// smaller than 3 and 0.7% smaller than 4, for about 5% more encoding time
/// per step.
const PREDICTOR_BITS: u8 = 2;
/// Size of the blocks of the predictor transform when they all use the same
/// predictor, in bits: the largest the format allows.
const SINGLE_PREDICTOR_BITS: u8 = 9;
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

    /// Adds the counts of `other`, which must have the same color cache size.
    fn add_histogram(&mut self, other: &Self) {
        for (counts, other_counts) in self.alphabets_mut().into_iter().zip(other.alphabets()) {
            for (count, &other_count) in counts.iter_mut().zip(other_counts) {
                *count += other_count;
            }
        }
        self.extra_bits += other.extra_bits;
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
    /// How hard the lossless encoding works to make the output smaller, from
    /// 0 (fastest) to 9 (smallest output). Defaults to 5.
    ///
    /// Higher values never change how the image decodes, only the encoding
    /// time and the output size.
    pub lossless_effort: u8,
}

/// Highest value of [`EncoderParams::lossless_effort`].
const MAX_LOSSLESS_EFFORT: u8 = 9;

/// When images with at most 256 colors use color indexing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ColorIndexing {
    /// Palettes of up to this many colors are used without trying any other
    /// encoding.
    direct_up_to: usize,
    /// Images with larger palettes, of up to this many colors, are encoded
    /// twice, keeping the smaller encoding: with the indices as they are, and
    /// with a predictor transform applied to them. The second encoding leaves
    /// out color indexing instead for more than 16 gray levels, or if
    /// [`EncoderParams::use_predictor_transform`] is not set.
    try_up_to: usize,
    /// Whether to never use the palettes of more than 16 gray levels, where
    /// indexing amounts to leaving out the predictor (see
    /// [`Palette::is_worth_trying`]).
    skip_gray_levels: bool,
}

/// The encoder settings of one value of [`EncoderParams::lossless_effort`].
///
/// | effort | parsing                   | color cache | color indexing: used | tried     | predictor modes | color transform |
/// |--------|---------------------------|-------------|----------------------|-----------|-----------------|-----------------|
/// | 0      | runs only                 | no          | never                | never     | top             | no              |
/// | 1      | LZ77, left and above only | no          | up to 256            | never     | top             | yes             |
/// | 2      | LZ77, left and above only | yes         | up to 256            | never     | top             | yes             |
/// | 3      | LZ77, chain 1, lazy       | yes         | up to 256            | never     | 4 common        | yes             |
/// | 4      | LZ77, chain 4, lazy       | yes         | up to 16             | 17 to 256 | 4 common        | yes             |
/// | 5      | LZ77, chain 12, lazy      | yes         | up to 16             | 17 to 256 | 4 common        | yes             |
/// | 6      | LZ77, chain 24, lazy      | yes         | up to 16             | 17 to 256 | all 14          | yes             |
/// | 7      | LZ77, chain 32, lazy      | yes         | never                | up to 256 | all 14          | yes             |
/// | 8      | LZ77, chain 48, lazy      | yes         | never                | up to 256 | all 14          | yes             |
/// | 9      | LZ77, chain 64, lazy      | yes         | never                | up to 256 | all 14          | yes             |
///
/// Effort 0 only applies the subtract green transform, a fixed predictor and
/// run-length coding.
///
/// Each parsing step was chosen on the test images for the best size
/// reduction per unit of encoding time. The color cache costs little time for
/// its gain, so it is only left out of the fastest settings; caches smaller
/// than the largest barely save time. Chains longer than 64 found no smaller
/// output.
///
/// Color indexing is used or tried depending on the number of colors of the
/// image. Where it is tried, the image is encoded twice: with the indices as
/// they are, and with a predictor transform applied to them. Which is smaller
/// depends on the image, and the predictor can also make it much larger; up to
/// 16 colors, where several indices are packed into a pixel, it helps less
/// often. Coding the colors without indexing is not tried, as it is rarely
/// smaller than both. Images of more than 16 gray levels, whose indices carry
/// no less information than the levels, are never indexed below effort 7; from
/// there, they are encoded with and without plain indexing.
///
/// The predictor modes apply when [`EncoderParams::use_predictor_transform`]
/// is set; the 4 common ones are left, top, select and gradient. A single mode
/// is used without evaluating it, which saves most of the time of the
/// predictor transform; fewer modes to evaluate save part of it. The color
/// transform takes about a third of the encoding time.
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
    /// LZ77 parsing, tried besides the run-length parsing; `None` for runs only.
    lz77: Option<Lz77Params>,
    /// Largest color cache tried, in bits; 0 for no color cache.
    max_cache_bits: u8,
    /// When images with at most 256 colors use color indexing.
    color_indexing: ColorIndexing,
    /// The predictor modes each block chooses from, in increasing order.
    predictor_modes: &'static [u8],
    /// Whether to search for a color transform.
    color_transform: bool,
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
        let lz77 = |max_chain_length, lazy_matching| {
            Some(Lz77Params {
                max_chain_length,
                lazy_matching,
            })
        };
        let (lz77, max_cache_bits) = match lossless_effort {
            0 => (None, 0),
            1 => (lz77(0, false), 0),
            2 => (lz77(0, false), MAX_CACHE_BITS),
            3 => (lz77(1, true), MAX_CACHE_BITS),
            4 => (lz77(4, true), MAX_CACHE_BITS),
            5 => (lz77(12, true), MAX_CACHE_BITS),
            6 => (lz77(24, true), MAX_CACHE_BITS),
            7 => (lz77(32, true), MAX_CACHE_BITS),
            8 => (lz77(48, true), MAX_CACHE_BITS),
            _ => (lz77(64, true), MAX_CACHE_BITS),
        };
        let (direct_up_to, try_up_to, skip_gray_levels) = match lossless_effort {
            0 => (0, 0, true),
            1..=3 => (MAX_PALETTE_SIZE, 0, true),
            4..=6 => (16, MAX_PALETTE_SIZE, true),
            _ => (0, MAX_PALETTE_SIZE, false),
        };
        let color_indexing = ColorIndexing {
            direct_up_to,
            try_up_to,
            skip_gray_levels,
        };
        let (predictor_modes, color_transform) = match lossless_effort {
            0 => (TOP_MODE, false),
            1 | 2 => (TOP_MODE, true),
            3..=5 => (COMMON_MODES, true),
            _ => (ALL_MODES, true),
        };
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
        Self {
            lz77,
            max_cache_bits,
            color_indexing,
            predictor_modes,
            color_transform,
            meta_prefix_codes,
        }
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
    let ColorIndexing {
        direct_up_to,
        try_up_to,
        skip_gray_levels,
    } = effort.color_indexing;
    let palette = if direct_up_to.max(try_up_to) > 0 {
        Palette::new(&argb).filter(|palette| !skip_gray_levels || palette.is_worth_trying())
    } else {
        None
    };
    match palette {
        Some(palette) if palette.len() <= direct_up_to => {
            let transforms = Transforms::ColorIndexing {
                palette: &palette,
                predictor: false,
            };
            write_image(w, argb, width, transforms, &effort)?;
        }
        Some(palette) if palette.len() <= try_up_to => {
            // Repeated patterns are best left to LZ77, while on smooth areas
            // neighboring indices are close and the predictor does better.
            // Encode both ways and keep the smaller.
            let encode = |argb: Vec<u32>, transforms: Transforms<'_>| -> io::Result<Vec<u8>> {
                let mut body = BitWriter {
                    writer: Vec::new(),
                    buffer: 0,
                    nbits: 0,
                };
                write_image(&mut body, argb, width, transforms, &effort)?;
                body.flush()?;
                Ok(body.writer)
            };
            let indexed = |predictor| Transforms::ColorIndexing {
                palette: &palette,
                predictor,
            };
            // Gray levels are as smooth as their indices, and need no table.
            let alternative = if params.use_predictor_transform && palette.is_worth_trying() {
                indexed(true)
            } else {
                spatial
            };
            let plain = encode(argb.clone(), indexed(false))?;
            let alternative = encode(argb, alternative)?;
            let body = if plain.len() <= alternative.len() {
                plain
            } else {
                alternative
            };
            // The header is 40 bits, or empty with implicit dimensions, so the
            // body starts on a byte boundary.
            debug_assert_eq!(w.nbits % 8, 0);
            w.flush()?;
            w.writer.write_all(&body)?;
        }
        _ => write_image(w, argb, width, spatial, &effort)?,
    }

    w.flush()?;
    Ok(())
}

/// The transforms applied to an image before entropy coding.
enum Transforms<'a> {
    /// Color indexing with this palette, then optionally a predictor transform
    /// on the indices.
    ColorIndexing {
        palette: &'a Palette,
        predictor: bool,
    },
    /// Subtract green, then optionally a predictor transform, then a color
    /// transform.
    Spatial { predictor: bool },
}

/// Writes the transforms and the entropy-coded pixels of the ARGB image `argb`,
/// `width` pixels wide, after the image header. The color table and the
/// transform images are coded with the same `effort` as the pixels.
fn write_image<W: Write>(
    w: &mut BitWriter<W>,
    mut argb: Vec<u32>,
    mut width: usize,
    transforms: Transforms<'_>,
    effort: &Effort,
) -> io::Result<()> {
    match transforms {
        Transforms::ColorIndexing { palette, predictor } => {
            // color indexing transform
            w.write_bits(0b111, 3)?;
            w.write_bits(palette.len() as u64 - 1, 8)?;
            // The color table is an image of its own, one row high.
            write_entropy_coded_image(w, &palette.delta_coded(), palette.len(), false, effort)?;

            argb = palette.index(&argb, width);
            width = palette.packed_width(width);

            if predictor {
                // The top-left pixel is predicted as opaque black. The decoder
                // ignores the alpha of the indices: making them opaque too
                // leaves zero as the only alpha residual, which costs no bits.
                for pixel in &mut argb {
                    *pixel |= 0xff00_0000;
                }
                write_predictor_transform(w, &mut argb, width, effort)?;
            }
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
                write_predictor_transform(w, &mut argb, width, effort)?;
            }

            // color transform, applied to the residuals of the predictor
            let multipliers = if effort.color_transform {
                apply_cross_color_transform(&mut argb, width, CROSS_COLOR_BITS)
            } else {
                Vec::new()
            };
            // Blocks without multipliers are left unchanged: if none has any,
            // the transform is omitted.
            if multipliers.iter().any(|&m| m != Multipliers::default()) {
                w.write_bits(0b011, 3)?;
                w.write_bits(u64::from(CROSS_COLOR_BITS - 2), 3)?;
                let multipliers: Vec<u32> =
                    multipliers.into_iter().map(Multipliers::to_argb).collect();
                let multipliers_width = width.div_ceil(1 << CROSS_COLOR_BITS);
                write_entropy_coded_image(w, &multipliers, multipliers_width, false, effort)?;
            }
        }
    }

    // transforms done
    w.write_bits(0x0, 1)?;

    write_entropy_coded_image(w, &argb, width, true, effort)
}

/// Replaces the pixels of `argb`, an image `width` pixels wide, by their
/// residuals from a predictor transform, and writes the transform.
fn write_predictor_transform<W: Write>(
    w: &mut BitWriter<W>,
    argb: &mut Vec<u32>,
    width: usize,
    effort: &Effort,
) -> io::Result<()> {
    let bits = if effort.predictor_modes.len() == 1 {
        SINGLE_PREDICTOR_BITS
    } else {
        PREDICTOR_BITS
    };
    let modes = apply_predictor_transform(argb, width, bits, effort.predictor_modes);
    w.write_bits(0b001, 3)?;
    w.write_bits(u64::from(bits - 2), 3)?;
    let modes_width = width.div_ceil(1 << bits);
    write_entropy_coded_image(w, &modes, modes_width, false, effort)
}

/// Writes an entropy-coded image: its color cache size, the (absent) meta
/// prefix codes if it is the main image, its prefix codes and its pixels.
/// `width` is the width of `argb`, which plane distance codes depend on;
/// `effort` sets how it is parsed and how large its color cache can be.
fn write_entropy_coded_image<W: Write>(
    w: &mut BitWriter<W>,
    argb: &[u32],
    width: usize,
    is_main_image: bool,
    effort: &Effort,
) -> io::Result<()> {
    // Parse into literals and backward references with each strategy and keep
    // the one that encodes smallest. Like libwebp, compare them without color
    // cache, then pick the best cache size for the winner only.
    let Parsed {
        refs,
        histogram: histogram_without_cache,
    } = match effort.lz77 {
        None => tokenize_runs(argb),
        Some(params) => [tokenize_runs(argb), parse_lz77(argb, width, params)]
            .into_iter()
            .min_by_key(|parsed| parsed.histogram.cost())
            .unwrap(),
    };
    let (cache_bits, histogram) = if effort.max_cache_bits == 0 {
        (0, histogram_without_cache)
    } else {
        let mut histograms = histograms_for_cache_sizes(
            &refs,
            argb,
            &histogram_without_cache,
            effort.max_cache_bits,
        );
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
        (cache_bits, histograms.swap_remove(cache_bits))
    };
    debug_assert!(histogram == Histogram::from_refs(&refs, argb, cache_bits as u8));
    let cache_bits = cache_bits as u8;

    // color cache
    if cache_bits > 0 {
        w.write_bits(1, 1)?;
        w.write_bits(u64::from(cache_bits), 4)?;
    } else {
        w.write_bits(0, 1)?;
    }

    if !is_main_image {
        // Only the main image may have meta prefix codes.
        return write_single_group(w, &refs, argb, cache_bits, &histogram);
    }
    let Some(params) = effort.meta_prefix_codes else {
        w.write_bits(0x0, 1)?; // no meta prefix codes
        return write_single_group(w, &refs, argb, cache_bits, &histogram);
    };
    let clusters = cluster_histograms(&refs, argb, width, cache_bits, params);
    if clusters.histograms.len() == 1 {
        w.write_bits(0x0, 1)?; // no meta prefix codes
        return write_single_group(w, &refs, argb, cache_bits, &histogram);
    }

    // Both encodings are written, and the smaller one kept.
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
    write_entropy_coded_image(
        &mut grouped,
        &entropy_image,
        clusters.blocks_x,
        false,
        effort,
    )?;
    let codes = clusters
        .histograms
        .iter()
        .map(|histogram| PrefixCodes::write(&mut grouped, histogram))
        .collect::<io::Result<Vec<_>>>()?;
    let (bits, blocks_x) = (clusters.bits, clusters.blocks_x);
    for_each_placed_symbol(&refs, argb, width, cache_bits, |x, y, symbol| {
        let group = clusters.block_groups[(y >> bits) * blocks_x + (x >> bits)];
        codes[usize::from(group)].write_symbol(&mut grouped, symbol)
    })?;

    let mut single = BitWriter::new();
    single.write_bits(0x0, 1)?; // no meta prefix codes
    write_single_group(&mut single, &refs, argb, cache_bits, &histogram)?;
    w.append(if grouped.bit_len() < single.bit_len() {
        &grouped
    } else {
        &single
    })
}

/// Writes the prefix codes built from `histogram` and the symbols of `refs`,
/// with a color cache of `cache_bits` bits.
fn write_single_group<W: Write>(
    w: &mut BitWriter<W>,
    refs: &BackwardRefs,
    argb: &[u32],
    cache_bits: u8,
    histogram: &Histogram,
) -> io::Result<()> {
    let codes = PrefixCodes::write(w, histogram)?;
    for_each_symbol(refs, argb, cache_bits, |symbol| {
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
    fn effort_settings_grow_with_effort() {
        let chain = |effort: Effort| effort.lz77.map_or(-1, |p| p.max_chain_length as i64);
        let settings: Vec<Effort> = (0..=MAX_LOSSLESS_EFFORT).map(Effort::new).collect();
        for pair in settings.windows(2) {
            assert!(chain(pair[0]) <= chain(pair[1]), "{pair:?}");
            assert!(pair[0].max_cache_bits <= pair[1].max_cache_bits, "{pair:?}");
            assert_ne!(pair[0], pair[1]);
            let [a, b] = [pair[0].color_indexing, pair[1].color_indexing];
            assert!(a.try_up_to <= b.try_up_to, "{pair:?}");
            assert!(a.skip_gray_levels >= b.skip_gray_levels, "{pair:?}");
            // The predictor either gains the color transform, or tries more
            // modes with the color transform kept.
            let more_modes = pair[0]
                .predictor_modes
                .iter()
                .all(|mode| pair[1].predictor_modes.contains(mode));
            assert!(
                (!pair[0].color_transform && pair[1].color_transform)
                    || (more_modes && pair[0].color_transform <= pair[1].color_transform),
                "{pair:?}"
            );
            if let (Some(a), Some(b)) = (pair[0].meta_prefix_codes, pair[1].meta_prefix_codes) {
                assert!(a.block_bits >= b.block_bits, "{pair:?}");
                assert!(a.max_blocks <= b.max_blocks, "{pair:?}");
                assert!(a.refinements <= b.refinements, "{pair:?}");
            }
        }
        assert_eq!(settings[0].meta_prefix_codes, None);
        assert!(settings[1..].iter().all(|s| s.meta_prefix_codes.is_some()));
        // Effort 0 is the plain encoder: a fixed predictor and runs.
        assert_eq!(
            settings[0],
            Effort {
                lz77: None,
                max_cache_bits: 0,
                color_indexing: ColorIndexing {
                    direct_up_to: 0,
                    try_up_to: 0,
                    skip_gray_levels: true,
                },
                predictor_modes: TOP_MODE,
                color_transform: false,
                meta_prefix_codes: None,
            }
        );
        for s in &settings[1..] {
            // Every image of at most 256 colors is at least considered.
            let ColorIndexing {
                direct_up_to,
                try_up_to,
                ..
            } = s.color_indexing;
            assert_eq!(direct_up_to.max(try_up_to), MAX_PALETTE_SIZE, "{s:?}");
        }
        assert_eq!(
            Effort::new(EncoderParams::default().lossless_effort),
            Effort {
                lz77: Some(Lz77Params {
                    max_chain_length: 12,
                    lazy_matching: true
                }),
                max_cache_bits: MAX_CACHE_BITS,
                color_indexing: ColorIndexing {
                    direct_up_to: 16,
                    try_up_to: MAX_PALETTE_SIZE,
                    skip_gray_levels: true,
                },
                predictor_modes: COMMON_MODES,
                color_transform: true,
                meta_prefix_codes: Some(MetaPrefixParams {
                    block_bits: 4,
                    max_blocks: 2048,
                    refinements: 2,
                    max_groups: 256,
                }),
            }
        );
    }

    #[test]
    fn every_lossless_effort_roundtrips() {
        // Repeated rows with noise, so that runs, LZ77 and the cache all matter.
        let (width, height) = (61, 37);
        let mut state = 0x2545_f491u32;
        let row: Vec<u8> = (0..width * 4)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state % 7) as u8 * 40
            })
            .collect();
        let rows: Vec<u8> = (0..height)
            .flat_map(|y| row.iter().map(move |&v| if y % 5 == 0 { v / 2 } else { v }))
            .collect();
        let mut images = vec![(width, height, rows)];

        // Few colors, so that color indexing is used, plus gray levels only,
        // which effort 7 and above alone try to index.
        let (width, height) = (37, 23);
        let colors = [[255, 0, 0, 255], [0, 200, 0, 255], [9, 9, 9, 0]];
        images.push((
            width,
            height,
            (0..width * height)
                .flat_map(|i| colors[(i * 7 / 5) as usize % 3])
                .collect(),
        ));
        images.push((
            width,
            height,
            (0..width * height)
                .flat_map(|i| {
                    let level = (i % 40) as u8 * 6;
                    [level, level, level, 255]
                })
                .collect(),
        ));

        // A gradient with noise and correlated channels, so that the predictor
        // and the color transform both have work to do.
        let (width, height) = (40, 24);
        let mut state = 0x9e37_79b9u32;
        images.push((
            width,
            height,
            (0..width * height)
                .flat_map(|pos| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let (x, y) = (pos % width, pos / width);
                    let green = (x * 5 + y * 3 + (state & 7)) as u8;
                    let red = green.wrapping_add((state >> 8) as u8 & 3);
                    let blue = green.wrapping_mul(2).wrapping_add((state >> 16) as u8 & 3);
                    [red, green, blue, 255 - (state >> 24) as u8 % 4]
                })
                .collect(),
        ));

        for (width, height, rgba) in &images {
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
                        .encode(rgba, *width, *height, ColorType::Rgba8)
                        .unwrap();

                    let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(webp)).unwrap();
                    let mut decoded = vec![0; decoder.output_buffer_size().unwrap()];
                    decoder.read_image(&mut decoded).unwrap();
                    assert_eq!(
                        &decoded, rgba,
                        "effort {lossless_effort}, predictor {use_predictor_transform}"
                    );
                }
            }
        }
    }

    #[test]
    fn predictor_on_indices_roundtrips() {
        // Smooth ramps over palettes of every packing, on widths that do not
        // fill the last packed pixel. The colors are unrelated to each other,
        // so that only the indices are smooth.
        for colors in [2u32, 4, 16, 17, 256] {
            let (width, height) = (83u32, 61u32);
            let mut palette: Vec<u32> = (0..colors)
                .map(|i| (i << 24) | (i.wrapping_mul(0x9e37_79b9) >> 8))
                .collect();
            palette.sort_unstable();
            let rgba: Vec<u8> = (0..width * height)
                .flat_map(|pos| {
                    let (x, y) = (pos % width, pos / width);
                    let index = (x * x / 16 + y * y / 8 + x * y / 32) % colors;
                    let [a, r, g, b] = palette[index as usize].to_be_bytes();
                    [r, g, b, a]
                })
                .collect();
            let argb: Vec<u32> = rgba
                .chunks_exact(4)
                .map(|p| u32::from_be_bytes([p[3], p[0], p[1], p[2]]))
                .collect();
            let palette = Palette::new(&argb).unwrap();
            assert_eq!(palette.len(), colors as usize);

            for lossless_effort in [1, 5, 9] {
                let effort = Effort::new(lossless_effort);
                let encode = |predictor| {
                    let mut w = BitWriter {
                        writer: Vec::new(),
                        buffer: 0,
                        nbits: 0,
                    };
                    w.write_bits(0x2f, 8).unwrap();
                    w.write_bits(u64::from(width) - 1, 14).unwrap();
                    w.write_bits(u64::from(height) - 1, 14).unwrap();
                    w.write_bits(1, 1).unwrap(); // alpha used
                    w.write_bits(0, 3).unwrap(); // version
                    let transforms = Transforms::ColorIndexing {
                        palette: &palette,
                        predictor,
                    };
                    write_image(&mut w, argb.clone(), width as usize, transforms, &effort).unwrap();
                    w.flush().unwrap();
                    w.writer
                };
                let predicted = encode(true);
                let mut decoded = vec![0; rgba.len()];
                crate::lossless::LosslessDecoder::new(std::io::Cursor::new(&predicted))
                    .decode_frame(width, height, false, &mut decoded)
                    .unwrap();
                assert_eq!(decoded, rgba, "{colors} colors, effort {lossless_effort}");

                // One index per pixel: the predictor must pay off here, and be
                // the one the encoder keeps where it tries both.
                if colors == 256 && lossless_effort >= 5 {
                    assert!(predicted.len() < encode(false).len());
                    let params = EncoderParams {
                        lossless_effort,
                        ..EncoderParams::default()
                    };
                    let mut out = Vec::new();
                    let color = ColorType::Rgba8;
                    encode_frame_lossless(&mut out, &rgba, width, height, color, params, false)
                        .unwrap();
                    assert_eq!(out, predicted);
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "lossless effort")]
    fn lossless_effort_above_the_maximum_panics() {
        encode_with_effort(MAX_LOSSLESS_EFFORT + 1);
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
        let effort = Effort::new(EncoderParams::default().lossless_effort);
        let mut grouped = BitWriter::new();
        write_entropy_coded_image(&mut grouped, &argb, width as usize, true, &effort).unwrap();
        let single_group = Effort {
            meta_prefix_codes: None,
            ..effort
        };
        let mut single = BitWriter::new();
        write_entropy_coded_image(&mut single, &argb, width as usize, true, &single_group).unwrap();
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
