//! Color transform: red and blue are decorrelated from green, and blue from
//! red, by subtracting a multiple of them. Each square block of pixels has its
//! own multipliers.

use super::entropy::SymbolCosts;

/// Multipliers of one block, in 3.5 fixed point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Multipliers {
    green_to_red: i8,
    green_to_blue: i8,
    red_to_blue: i8,
}

impl Multipliers {
    /// The pixel that stores these multipliers in the transform image. Alpha is
    /// left at zero, the cheapest constant.
    pub(super) fn to_argb(self) -> u32 {
        u32::from_be_bytes([
            0,
            self.red_to_blue as u8,
            self.green_to_blue as u8,
            self.green_to_red as u8,
        ])
    }

    /// Applies the forward transform to an ARGB pixel.
    #[inline]
    fn apply(self, argb: u32) -> u32 {
        let [alpha, red, green, blue] = argb.to_be_bytes();
        let new_red = red.wrapping_sub(delta(self.green_to_red, green));
        // The decoder adds the red term with red already restored, so it uses
        // the original red here.
        let new_blue = blue
            .wrapping_sub(delta(self.green_to_blue, green))
            .wrapping_sub(delta(self.red_to_blue, red));
        u32::from_be_bytes([alpha, new_red, green, new_blue])
    }
}

/// Product of a multiplier and a channel value, both signed, in 3.5 fixed point.
#[inline(always)]
fn delta(multiplier: i8, value: u8) -> u8 {
    ((i32::from(multiplier) * i32::from(value as i8)) >> 5) as u8
}

/// Smallest decrease of the estimated cost, in bits, that makes the search
/// move to another value.
const MIN_GAIN: f32 = 1e-3;

/// Steps of the search for the best multipliers, from coarse to fine; together
/// they reach every value.
const SEARCH_STEPS: [i16; 7] = [64, 32, 16, 8, 4, 2, 1];

/// Returns whichever of `candidates` and the values reached from the best of
/// them by moving one coordinate by each of `SEARCH_STEPS` costs the least.
fn search<const N: usize>(candidates: &[[i8; N]], mut cost: impl FnMut([i8; N]) -> f32) -> [i8; N] {
    let mut best = (f32::INFINITY, [0; N]);
    let mut try_value = |value: [i8; N], best: &mut (f32, [i8; N])| {
        let value_cost = cost(value);
        // Ties, up to rounding errors, keep the earlier value: the candidates
        // come first, from no transform to the neighbors.
        if value_cost < best.0 - MIN_GAIN {
            *best = (value_cost, value);
        }
    };
    for &candidate in candidates {
        try_value(candidate, &mut best);
    }
    for step in SEARCH_STEPS {
        let center = best.1;
        for coordinate in 0..N {
            for direction in [-step, step] {
                let mut value = center;
                value[coordinate] =
                    (i16::from(center[coordinate]) + direction).clamp(-128, 127) as i8;
                if value != center {
                    try_value(value, &mut best);
                }
            }
        }
    }
    best.1
}

/// Number of blocks of `1 << bits` pixels needed to cover `size` pixels.
fn blocks(size: usize, bits: u8) -> usize {
    size.div_ceil(1 << bits)
}

/// Chooses the multipliers of each block of `1 << bits` by `1 << bits` pixels
/// of `argb`, an image `width` pixels wide, and applies the transform.
///
/// Returns the multipliers of the blocks, in raster order.
pub(super) fn apply_cross_color_transform(
    argb: &mut [u32],
    width: usize,
    bits: u8,
) -> Vec<Multipliers> {
    let height = argb.len() / width;
    let (blocks_x, blocks_y) = (blocks(width, bits), blocks(height, bits));
    let block_size = 1 << bits;

    let mut red_costs = SymbolCosts::new();
    let mut blue_costs = SymbolCosts::new();
    // The multipliers are coded too: reusing common ones is cheaper.
    let mut multiplier_costs = [(); 3].map(|()| SymbolCosts::new());
    // Every candidate codes the same values, so costs relative to the total
    // count compare the same.
    // The distinct (green, red, blue) values of the block, with their counts:
    // residuals repeat a lot, so evaluating each distinct value once is much
    // faster than evaluating every pixel.
    let mut keys: Vec<u32> = Vec::with_capacity(block_size * block_size);
    let mut green_red: Vec<(u8, u8, f32)> = Vec::new();
    let mut green_red_blue: Vec<(u8, u8, u8, f32)> = Vec::new();
    let mut multipliers: Vec<Multipliers> = Vec::with_capacity(blocks_x * blocks_y);
    for block_y in 0..blocks_y {
        let rows = block_y * block_size..((block_y + 1) * block_size).min(height);
        for block_x in 0..blocks_x {
            let columns = block_x * block_size..((block_x + 1) * block_size).min(width);
            keys.clear();
            for y in rows.clone() {
                // Keyed as green, red, blue from the most significant byte, so
                // that sorting groups equal green and red values together.
                keys.extend(argb[y * width..][columns.clone()].iter().map(|&pixel| {
                    let [_, red, green, blue] = pixel.to_be_bytes();
                    u32::from_be_bytes([0, green, red, blue])
                }));
            }
            keys.sort_unstable();
            green_red_blue.clear();
            green_red.clear();
            for &key in &keys {
                let [_, green, red, blue] = key.to_be_bytes();
                match green_red_blue.last_mut() {
                    Some(last) if (last.0, last.1, last.2) == (green, red, blue) => last.3 += 1.0,
                    _ => green_red_blue.push((green, red, blue, 1.0)),
                }
                match green_red.last_mut() {
                    Some(last) if (last.0, last.1) == (green, red) => last.2 += 1.0,
                    _ => green_red.push((green, red, 1.0)),
                }
            }

            // Start from no transform and from the neighbors' multipliers:
            // similar blocks often share them, which also makes the transform
            // image cheaper.
            let left = (block_x > 0).then(|| multipliers[multipliers.len() - 1]);
            let top = (block_y > 0).then(|| multipliers[multipliers.len() - blocks_x]);
            let neighbors = [Some(Multipliers::default()), left, top];
            let neighbors = neighbors.iter().flatten();

            let red_candidates: Vec<[i8; 1]> =
                neighbors.clone().map(|m| [m.green_to_red]).collect();
            let [green_to_red] = search(&red_candidates, |[green_to_red]| {
                let red_bits: f32 = green_red
                    .iter()
                    .map(|&(green, red, count)| {
                        count
                            * red_costs.relative_bits(red.wrapping_sub(delta(green_to_red, green)))
                    })
                    .sum();
                red_bits + multiplier_costs[0].bits(green_to_red as u8)
            });

            let blue_candidates: Vec<[i8; 2]> = neighbors
                .map(|m| [m.green_to_blue, m.red_to_blue])
                .collect();
            let [green_to_blue, red_to_blue] =
                search(&blue_candidates, |[green_to_blue, red_to_blue]| {
                    let blue_bits: f32 = green_red_blue
                        .iter()
                        .map(|&(green, red, blue, count)| {
                            count
                                * blue_costs.relative_bits(
                                    blue.wrapping_sub(delta(green_to_blue, green))
                                        .wrapping_sub(delta(red_to_blue, red)),
                                )
                        })
                        .sum();
                    blue_bits
                        + multiplier_costs[1].bits(green_to_blue as u8)
                        + multiplier_costs[2].bits(red_to_blue as u8)
                });

            let chosen = Multipliers {
                green_to_red,
                green_to_blue,
                red_to_blue,
            };
            for y in rows.clone() {
                for pixel in &mut argb[y * width..][columns.clone()] {
                    *pixel = chosen.apply(*pixel);
                }
            }
            for y in rows.clone() {
                let transformed = &argb[y * width..][columns.clone()];
                red_costs.add(transformed.iter().map(|&p| (p >> 16) as u8));
                blue_costs.add(transformed.iter().map(|&p| p as u8));
            }
            red_costs.update();
            blue_costs.update();
            for (cost, value) in multiplier_costs.iter_mut().zip([
                chosen.green_to_red,
                chosen.green_to_blue,
                chosen.red_to_blue,
            ]) {
                cost.add(std::iter::once(value as u8));
                cost.update();
            }
            multipliers.push(chosen);
        }
    }
    multipliers
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inverse transform as the decoder applies it.
    fn unapply(argb: &mut [u32], width: usize, bits: u8, multipliers: &[Multipliers]) {
        let blocks_x = blocks(width, bits);
        for (pos, pixel) in argb.iter_mut().enumerate() {
            let (x, y) = (pos % width, pos / width);
            let pixel_multipliers = multipliers[(y >> bits) * blocks_x + (x >> bits)].to_argb();
            let [_, red_to_blue, green_to_blue, green_to_red] = pixel_multipliers.to_be_bytes();
            let [alpha, red, green, blue] = pixel.to_be_bytes();
            let red = red.wrapping_add(delta(green_to_red as i8, green));
            let blue = blue
                .wrapping_add(delta(green_to_blue as i8, green))
                .wrapping_add(delta(red_to_blue as i8, red));
            *pixel = u32::from_be_bytes([alpha, red, green, blue]);
        }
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

    #[test]
    fn delta_matches_the_specification() {
        for multiplier in i8::MIN..=i8::MAX {
            for value in 0..=255u8 {
                let expected = (i32::from(multiplier) * i32::from(value as i8)) >> 5;
                assert_eq!(delta(multiplier, value), expected as u8);
            }
        }
    }

    #[test]
    fn roundtrip() {
        let mut next = pseudo_random(0x1234_5678);
        for (width, height) in [(1, 1), (7, 3), (40, 33)] {
            for bits in [2, 4] {
                let argb: Vec<u32> = (0..width * height).map(|_| next()).collect();
                let mut transformed = argb.clone();
                let multipliers = apply_cross_color_transform(&mut transformed, width, bits);
                assert_eq!(
                    multipliers.len(),
                    blocks(width, bits) * blocks(height, bits)
                );
                unapply(&mut transformed, width, bits, &multipliers);
                assert_eq!(transformed, argb);
            }
        }
    }

    #[test]
    fn correlated_channels_are_decorrelated() {
        // Red and blue are linear functions of green plus a little noise: the
        // transform should remove most of their spread.
        let mut next = pseudo_random(0x9e37_79b9);
        let width = 64;
        let argb: Vec<u32> = (0..width * 64)
            .map(|_| {
                let green = (next() % 64) as u8;
                let red = green.wrapping_mul(2).wrapping_add((next() % 3) as u8);
                let blue = green.wrapping_add(red / 2);
                u32::from_be_bytes([255, red, green, blue])
            })
            .collect();
        let distinct = |pixels: &[u32], shift: u32| {
            let mut seen = [false; 256];
            pixels
                .iter()
                .for_each(|&p| seen[((p >> shift) & 0xff) as usize] = true);
            seen.iter().filter(|&&s| s).count()
        };
        let mut transformed = argb.clone();
        let multipliers = apply_cross_color_transform(&mut transformed, width, 5);
        assert!(multipliers.iter().all(|m| m.green_to_red != 0));
        assert!(distinct(&transformed, 16) * 4 < distinct(&argb, 16));
    }
}
