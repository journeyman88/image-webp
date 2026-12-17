use std::io::{self, Write};

use crate::{ColorType, EncodingError};
use backward_refs::{tokenize_runs, Segment};
use cross_color::{apply_cross_color_transform, Multipliers};
use huffman::write_huffman_tree;
use predictor::{apply_predictor_transform, ALL_MODES, COMMON_MODES, SELECT_MODE};

mod backward_refs;
mod cross_color;
mod entropy;
mod huffman;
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
    fn from_segments<'a>(segments: impl Iterator<Item = Segment<'a>>) -> Self {
        let mut histogram = Self {
            green: [0; NUM_GREEN_SYMBOLS],
            red: [0; 256],
            blue: [0; 256],
            alpha: [0; 256],
            distance: [0; NUM_DISTANCE_SYMBOLS],
        };
        for segment in segments {
            for &argb in segment.literals {
                histogram.alpha[(argb >> 24) as usize] += 1;
                histogram.red[(argb >> 16) as usize & 0xff] += 1;
                histogram.green[(argb >> 8) as usize & 0xff] += 1;
                histogram.blue[argb as usize & 0xff] += 1;
            }
            if let Some(backward_ref) = segment.backward_ref {
                let (length_symbol, _, _) = prefix_encode(u32::from(backward_ref.len));
                histogram.green[256 + length_symbol as usize] += 1;
                let (distance_symbol, _, _) = prefix_encode(backward_ref.code);
                histogram.distance[distance_symbol as usize] += 1;
            }
        }
        histogram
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

/// Writes the entropy-coded pixel stream.
fn write_segments<'a, W: Write>(
    w: &mut BitWriter<W>,
    segments: impl Iterator<Item = Segment<'a>>,
    green: &PrefixCode<NUM_GREEN_SYMBOLS>,
    red: &PrefixCode<256>,
    blue: &PrefixCode<256>,
    alpha: &PrefixCode<256>,
    distance: &PrefixCode<NUM_DISTANCE_SYMBOLS>,
) -> io::Result<()> {
    for segment in segments {
        for &argb in segment.literals {
            // The four channel codes are at most 15 bits each, so they fit in one write.
            let (green_code, green_len) = green.get((argb >> 8) as usize & 0xff);
            let (red_code, red_len) = red.get((argb >> 16) as usize & 0xff);
            let (blue_code, blue_len) = blue.get(argb as usize & 0xff);
            let (alpha_code, alpha_len) = alpha.get((argb >> 24) as usize);

            let code = green_code
                | (red_code << green_len)
                | (blue_code << (green_len + red_len))
                | (alpha_code << (green_len + red_len + blue_len));
            w.write_bits(code, green_len + red_len + blue_len + alpha_len)?;
        }
        if let Some(backward_ref) = segment.backward_ref {
            let (symbol, extra_bits, extra_value) = prefix_encode(u32::from(backward_ref.len));
            let (symbol_code, symbol_len) = green.get(256 + symbol as usize);
            w.write_bits(symbol_code, symbol_len)?;
            w.write_bits(u64::from(extra_value), extra_bits)?;

            let (symbol, extra_bits, extra_value) = prefix_encode(backward_ref.code);
            let (symbol_code, symbol_len) = distance.get(symbol as usize);
            w.write_bits(symbol_code, symbol_len)?;
            w.write_bits(u64::from(extra_value), extra_bits)?;
        }
    }
    Ok(())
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
/// | effort | predictor modes tried         | color transform |
/// |--------|-------------------------------|-----------------|
/// | 0      | select only                   | no              |
/// | 1, 2   | select only                   | yes             |
/// | 3, 4   | left, top, select, gradient   | yes             |
/// | 5 to 9 | all 14                        | yes             |
///
/// The predictor modes apply when [`EncoderParams::use_predictor_transform`]
/// is set. A single mode is used without evaluating it, which saves most of
/// the time of the predictor transform; fewer modes to evaluate save part of
/// it. The color transform takes about a third of the encoding time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Effort {
    /// The predictor modes each block chooses from, in increasing order.
    predictor_modes: &'static [u8],
    /// Whether to search for a color transform.
    color_transform: bool,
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
        let (predictor_modes, color_transform) = match lossless_effort {
            0 => (SELECT_MODE, false),
            1 | 2 => (SELECT_MODE, true),
            3 | 4 => (COMMON_MODES, true),
            _ => (ALL_MODES, true),
        };
        Self {
            predictor_modes,
            color_transform,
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
    let width = width as usize;

    // Transforms are written in the order the encoder applies them; the
    // decoder undoes them in reverse.

    // subtract green transform
    w.write_bits(0b101, 3)?;
    for pixel in &mut argb {
        *pixel = subtract_green(*pixel);
    }

    // predictor transform
    if params.use_predictor_transform {
        let modes =
            apply_predictor_transform(&mut argb, width, PREDICTOR_BITS, effort.predictor_modes);
        w.write_bits(0b001, 3)?;
        w.write_bits(u64::from(PREDICTOR_BITS - 2), 3)?;
        w.write_bits(0x0, 1)?; // no color cache
        write_pixels(w, &modes)?;
    }

    // color transform, applied to the residuals of the predictor
    let multipliers = if effort.color_transform {
        apply_cross_color_transform(&mut argb, width, CROSS_COLOR_BITS)
    } else {
        Vec::new()
    };
    // Blocks without multipliers are left unchanged: if none has any, the
    // transform is omitted.
    if multipliers.iter().any(|&m| m != Multipliers::default()) {
        w.write_bits(0b011, 3)?;
        w.write_bits(u64::from(CROSS_COLOR_BITS - 2), 3)?;
        w.write_bits(0x0, 1)?; // no color cache
        let multipliers: Vec<u32> = multipliers.into_iter().map(Multipliers::to_argb).collect();
        write_pixels(w, &multipliers)?;
    }

    // transforms done
    w.write_bits(0x0, 1)?;

    // color cache
    w.write_bits(0x0, 1)?;

    // meta-huffman codes
    w.write_bits(0x0, 1)?;

    write_pixels(w, &argb)?;

    w.flush()?;
    Ok(())
}

/// Writes the prefix codes and the pixel stream of an entropy-coded image,
/// which follow its color cache and meta prefix code fields.
fn write_pixels<W: Write>(w: &mut BitWriter<W>, argb: &[u32]) -> io::Result<()> {
    // parse into literals and backward references
    let refs = tokenize_runs(argb);

    let histogram = Histogram::from_segments(refs.segments(argb));

    // compute and write huffman codes
    let mut green = PrefixCode::<NUM_GREEN_SYMBOLS>::new();
    let mut red = PrefixCode::<256>::new();
    let mut blue = PrefixCode::<256>::new();
    let mut alpha = PrefixCode::<256>::new();
    let mut distance = PrefixCode::<NUM_DISTANCE_SYMBOLS>::new();

    // Channels that are constant (red and blue of gray images, alpha of opaque
    // ones) have a single symbol, which is written as a zero-cost simple code.
    green.write_tree(w, &histogram.green)?;
    red.write_tree(w, &histogram.red)?;
    blue.write_tree(w, &histogram.blue)?;
    alpha.write_tree(w, &histogram.alpha)?;
    distance.write_tree(w, &histogram.distance)?;

    // write image data
    write_segments(
        w,
        refs.segments(argb),
        &green,
        &red,
        &blue,
        &alpha,
        &distance,
    )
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
        let settings: Vec<Effort> = (0..=MAX_LOSSLESS_EFFORT).map(Effort::new).collect();
        for pair in settings.windows(2) {
            // Each level either adds the color transform, or tries more
            // predictor modes with the color transform kept.
            let more_modes = pair[0]
                .predictor_modes
                .iter()
                .all(|mode| pair[1].predictor_modes.contains(mode));
            assert!(
                (!pair[0].color_transform && pair[1].color_transform)
                    || (more_modes && pair[0].color_transform <= pair[1].color_transform),
                "{pair:?}"
            );
        }
        // The default keeps the settings the encoder had before the parameter.
        assert_eq!(
            Effort::new(EncoderParams::default().lossless_effort),
            Effort {
                predictor_modes: ALL_MODES,
                color_transform: true,
            }
        );
    }

    #[test]
    fn every_lossless_effort_roundtrips() {
        // A gradient with noise and correlated channels, so that the predictor
        // and the color transform both have work to do.
        let (width, height) = (40u32, 24u32);
        let mut state = 0x2545_f491u32;
        let rgba: Vec<u8> = (0..width * height)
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
            .collect();
        for lossless_effort in 0..=MAX_LOSSLESS_EFFORT {
            for use_predictor_transform in [false, true] {
                let params = EncoderParams {
                    lossless_effort,
                    use_predictor_transform,
                    ..EncoderParams::default()
                };
                let mut webp = Vec::new();
                let mut encoder = crate::WebPEncoder::new(&mut webp);
                encoder.set_params(params);
                encoder
                    .encode(&rgba, width, height, ColorType::Rgba8)
                    .unwrap();

                let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(webp)).unwrap();
                let mut decoded = vec![0; decoder.output_buffer_size().unwrap()];
                decoder.read_image(&mut decoded).unwrap();
                assert_eq!(decoded, rgba, "effort {lossless_effort}");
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
