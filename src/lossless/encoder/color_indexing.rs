//! Color indexing transform: an image with at most 256 colors is coded as a
//! color table and, for each pixel, its index into the table.

use super::sub_pixels;

/// Largest color table the format allows.
pub(super) const MAX_PALETTE_SIZE: usize = 256;

/// Number of bits of the slots of [`ColorMap`]: 2048 slots keep it at most
/// one eighth full, so probe sequences stay short.
const COLOR_MAP_BITS: u32 = 11;

/// Hash table from colors to their index in the palette, with open addressing
/// and linear probing.
struct ColorMap {
    colors: Vec<u32>,
    /// Index plus one of the color in each slot, or 0 for an empty slot.
    entries: Vec<u16>,
}

impl ColorMap {
    fn new() -> Self {
        Self {
            colors: vec![0; 1 << COLOR_MAP_BITS],
            entries: vec![0; 1 << COLOR_MAP_BITS],
        }
    }

    /// Slot of `color`, or of the empty slot where it would be inserted.
    #[inline]
    fn slot(&self, color: u32) -> usize {
        let mask = (1 << COLOR_MAP_BITS) - 1;
        let mut slot = (color.wrapping_mul(0x9e37_79b9) >> (32 - COLOR_MAP_BITS)) as usize;
        while self.entries[slot] != 0 && self.colors[slot] != color {
            slot = (slot + 1) & mask;
        }
        slot
    }
}

/// The colors of an image with at most [`MAX_PALETTE_SIZE`] of them.
pub(super) struct Palette {
    /// Distinct ARGB colors, in increasing order.
    colors: Vec<u32>,
    /// Index of each color in `colors`.
    indices: ColorMap,
}

impl Palette {
    /// Returns the palette of `argb`, or `None` if it has too many colors.
    pub(super) fn new(argb: &[u32]) -> Option<Self> {
        let mut indices = ColorMap::new();
        let mut colors = Vec::with_capacity(MAX_PALETTE_SIZE);
        let mut previous = None;
        for &pixel in argb {
            // Neighbors are often equal: skip the lookup for them.
            if previous == Some(pixel) {
                continue;
            }
            previous = Some(pixel);
            let slot = indices.slot(pixel);
            if indices.entries[slot] == 0 {
                if colors.len() == MAX_PALETTE_SIZE {
                    return None;
                }
                colors.push(pixel);
                indices.colors[slot] = pixel;
                // Any nonzero value marks the slot used; the indices are set
                // once the colors are sorted.
                indices.entries[slot] = 1;
            }
        }
        // Sorting makes consecutive entries close, which keeps the
        // delta-coded color table cheap. The order of the indices does not
        // matter for their entropy.
        colors.sort_unstable();
        for (index, &color) in colors.iter().enumerate() {
            let slot = indices.slot(color);
            indices.entries[slot] = index as u16 + 1;
        }
        Some(Self { colors, indices })
    }

    /// Index of `color`, which must be in the palette.
    #[inline]
    fn index_of(&self, color: u32) -> u32 {
        let entry = self.indices.entries[self.indices.slot(color)];
        debug_assert!(entry != 0);
        u32::from(entry) - 1
    }

    pub(super) fn len(&self) -> usize {
        self.colors.len()
    }

    /// Whether indexing can pay off compared with coding the colors directly.
    ///
    /// It cannot when the colors are more than 16 shades of gray with the same
    /// alpha: sorted, their indices just renumber the gray levels in the same
    /// order, and with no packing the index image carries the same symbols as
    /// the green channel of the image itself, minus the predictor and plus
    /// the color table.
    pub(super) fn is_worth_trying(&self) -> bool {
        let alpha = self.colors[0] >> 24;
        let is_gray_level = |&color: &u32| {
            let [a, r, g, b] = color.to_be_bytes();
            u32::from(a) == alpha && r == g && g == b
        };
        self.width_bits() > 0 || !self.colors.iter().all(is_gray_level)
    }

    /// Base-2 logarithm of the number of indices packed into one pixel: small
    /// palettes pack 8, 4 or 2 indices into the green channel.
    pub(super) fn width_bits(&self) -> u8 {
        match self.colors.len() {
            0..=2 => 3,
            3..=4 => 2,
            5..=16 => 1,
            _ => 0,
        }
    }

    /// The color table as written to the bitstream: each entry is the
    /// difference from the previous one, channel by channel.
    pub(super) fn delta_coded(&self) -> Vec<u32> {
        let mut previous = 0;
        self.colors
            .iter()
            .map(|&color| {
                let delta = sub_pixels(color, previous);
                previous = color;
                delta
            })
            .collect()
    }

    /// Replaces each pixel of `argb`, an image `width` pixels wide, by its
    /// index into the palette, packed `1 << width_bits()` indices per pixel.
    /// Returns the packed image, `packed_width(width)` pixels wide.
    ///
    /// The indices are stored in the green channel, the other channels are
    /// zero; within a pixel, the first index takes the least significant bits.
    pub(super) fn index(&self, argb: &[u32], width: usize) -> Vec<u32> {
        let width_bits = self.width_bits();
        let bits_per_index = 8 >> width_bits;
        let packed_width = self.packed_width(width);

        let mut packed = Vec::with_capacity(packed_width * (argb.len() / width));
        let mut previous = (self.colors[0], 0u32);
        for row in argb.chunks_exact(width) {
            for chunk in row.chunks(1 << width_bits) {
                let mut indices = 0;
                for (i, &pixel) in chunk.iter().enumerate() {
                    if pixel != previous.0 {
                        previous = (pixel, self.index_of(pixel));
                    }
                    indices |= previous.1 << (i * bits_per_index);
                }
                packed.push(indices << 8);
            }
        }
        packed
    }

    /// Width of the packed image of an image `width` pixels wide.
    pub(super) fn packed_width(&self, width: usize) -> usize {
        width.div_ceil(1 << self.width_bits())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decoder-side inverse of the transform, as the specification describes it.
    fn unindex(palette: &Palette, packed: &[u32], width: usize) -> Vec<u32> {
        let mut colors = Vec::new();
        let mut previous = 0u32;
        for &delta in &palette.delta_coded() {
            let color = u32::from_le_bytes(std::array::from_fn(|i| {
                delta.to_le_bytes()[i].wrapping_add(previous.to_le_bytes()[i])
            }));
            colors.push(color);
            previous = color;
        }

        let width_bits = palette.width_bits();
        let bits_per_index = 8 >> width_bits;
        let packed_width = palette.packed_width(width);
        let mut out = Vec::new();
        for row in packed.chunks_exact(packed_width) {
            for x in 0..width {
                let green = (row[x >> width_bits] >> 8) & 0xff;
                let shift = (x & ((1 << width_bits) - 1)) * bits_per_index;
                let index = (green >> shift) & ((1 << bits_per_index) - 1);
                out.push(colors.get(index as usize).copied().unwrap_or(0));
            }
        }
        out
    }

    fn image(len: usize, colors: u32) -> Vec<u32> {
        let mut state = 0x2545_f491u32;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                // Spread the colors over all channels, alpha included.
                (state % colors).wrapping_mul(0x9e37_79b9)
            })
            .collect()
    }

    #[test]
    fn roundtrip_for_every_packing() {
        for colors in [1, 2, 3, 4, 5, 16, 17, 255, 256] {
            for width in [1, 2, 3, 7, 8, 9, 31] {
                let argb = image(width * 5, colors);
                let palette = Palette::new(&argb).unwrap();
                assert!(palette.len() <= colors as usize);
                let packed = palette.index(&argb, width);
                assert_eq!(packed.len(), palette.packed_width(width) * 5);
                assert!(packed.iter().all(|&p| p & 0xffff_00ff == 0));
                assert_eq!(unindex(&palette, &packed, width), argb, "{colors} {width}");
            }
        }
    }

    #[test]
    fn width_bits_follow_the_palette_size() {
        let width_bits = |colors: u32| {
            let argb: Vec<u32> = (0..colors).collect();
            Palette::new(&argb).unwrap().width_bits()
        };
        assert_eq!(width_bits(1), 3);
        assert_eq!(width_bits(2), 3);
        assert_eq!(width_bits(3), 2);
        assert_eq!(width_bits(4), 2);
        assert_eq!(width_bits(5), 1);
        assert_eq!(width_bits(16), 1);
        assert_eq!(width_bits(17), 0);
        assert_eq!(width_bits(256), 0);
    }

    #[test]
    fn gray_levels_are_not_worth_indexing() {
        let gray = |level: u32, alpha: u32| (alpha << 24) | (level * 0x01_0101);
        let levels = |n: u32, alpha: fn(u32) -> u32| {
            let argb: Vec<u32> = (0..n).map(|l| gray(l, alpha(l))).collect();
            Palette::new(&argb).unwrap().is_worth_trying()
        };
        assert!(!levels(17, |_| 0xff));
        assert!(!levels(256, |_| 0x80));
        // Packed indices or other colors can still pay off.
        assert!(levels(16, |_| 0xff));
        assert!(levels(17, |l| l & 1));
        let mut argb: Vec<u32> = (0..100).map(|l| gray(l, 0xff)).collect();
        argb.push(0xff10_2030);
        assert!(Palette::new(&argb).unwrap().is_worth_trying());
    }

    #[test]
    fn too_many_colors() {
        let argb: Vec<u32> = (0..=MAX_PALETTE_SIZE as u32).collect();
        assert!(Palette::new(&argb).is_none());
        assert_eq!(Palette::new(&argb[1..]).unwrap().len(), MAX_PALETTE_SIZE);
    }
}
