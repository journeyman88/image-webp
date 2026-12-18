//! Predictor transform: each pixel is coded as its difference from a
//! prediction made from already decoded neighbors. The image is split into
//! square blocks, and each block uses the predictor that suits it best.

use super::entropy::SymbolCosts;
use super::sub_pixels;

/// Number of predictor modes defined by the format.
const NUM_MODES: u8 = 14;

/// Every predictor mode, in mode order.
pub(super) const ALL_MODES: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
/// Left, top, select and gradient (clamped `left + top - top_left`): on the
/// test images, these four keep most of the gain of trying every mode.
pub(super) const COMMON_MODES: &[u8] = &[1, 2, 11, 12];
/// Top alone, the cheapest mode to compute along with left.
pub(super) const TOP_MODE: &[u8] = &[2];

/// Prediction of the top-left pixel, and of mode 0: opaque black.
const BLACK: u32 = 0xff00_0000;

/// Bytewise floor of the average of two pixels.
#[inline(always)]
const fn average2(a: u32, b: u32) -> u32 {
    (a & b) + (((a ^ b) >> 1) & 0x7f7f_7f7f)
}

/// Applies `f` to the four channels of the given pixels.
#[inline(always)]
fn per_channel<const N: usize>(pixels: [u32; N], f: impl Fn([i16; N]) -> u8) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|channel| {
        f(pixels.map(|pixel| i16::from(pixel.to_le_bytes()[channel])))
    }))
}

/// Whichever of `left` and `top` is closer to the gradient prediction
/// `left + top - top_left`, by Manhattan distance; `top` on a tie.
#[inline(always)]
fn select(left: u32, top: u32, top_left: u32) -> u32 {
    let distance = |a: u32, b: u32| -> i16 {
        a.to_le_bytes()
            .iter()
            .zip(b.to_le_bytes())
            .map(|(&a, b)| (i16::from(a) - i16::from(b)).abs())
            .sum()
    };
    // |prediction - left| = |top - top_left| and |prediction - top| = |left - top_left|.
    if distance(top, top_left) < distance(left, top_left) {
        left
    } else {
        top
    }
}

/// Prediction of mode `mode` from the left, top, top-right and top-left
/// neighbors.
#[inline(always)]
fn predict(mode: u8, left: u32, top: u32, top_right: u32, top_left: u32) -> u32 {
    match mode {
        0 => BLACK,
        1 => left,
        2 => top,
        3 => top_right,
        4 => top_left,
        5 => average2(average2(left, top_right), top),
        6 => average2(left, top_left),
        7 => average2(left, top),
        8 => average2(top_left, top),
        9 => average2(top, top_right),
        10 => average2(average2(left, top_left), average2(top, top_right)),
        11 => select(left, top, top_left),
        12 => per_channel([left, top, top_left], |[l, t, tl]| {
            (l + t - tl).clamp(0, 255) as u8
        }),
        13 => per_channel([average2(left, top), top_left], |[a, tl]| {
            (a + (a - tl) / 2).clamp(0, 255) as u8
        }),
        _ => unreachable!(),
    }
}

/// Predictions of all modes, in mode order, from the left, top, top-right and
/// top-left neighbors.
#[inline(always)]
fn all_predictions(
    left: u32,
    top: u32,
    top_right: u32,
    top_left: u32,
) -> [u32; NUM_MODES as usize] {
    let left_top_left = average2(left, top_left);
    let top_top_right = average2(top, top_right);
    let left_top = average2(left, top);
    [
        BLACK,
        left,
        top,
        top_right,
        top_left,
        average2(average2(left, top_right), top),
        left_top_left,
        left_top,
        average2(top_left, top),
        top_top_right,
        average2(left_top_left, top_top_right),
        select(left, top, top_left),
        per_channel([left, top, top_left], |[l, t, tl]| {
            (l + t - tl).clamp(0, 255) as u8
        }),
        per_channel([left_top, top_left], |[a, tl]| {
            (a + (a - tl) / 2).clamp(0, 255) as u8
        }),
    ]
}

/// Prediction of the pixel at `pos` (column `x`) of an image `width` pixels
/// wide, as the decoder makes it: the first row uses the left pixel and the
/// first column the top pixel, whatever the mode.
#[inline(always)]
fn predict_at(argb: &[u32], width: usize, pos: usize, x: usize, mode: u8) -> u32 {
    if pos < width {
        if pos == 0 {
            BLACK
        } else {
            argb[pos - 1]
        }
    } else if x == 0 {
        argb[pos - width]
    } else {
        // In the last column the top-right pixel is the first one of the
        // current row, which is where linear addressing leads.
        predict(
            mode,
            argb[pos - 1],
            argb[pos - width],
            argb[pos - width + 1],
            argb[pos - width - 1],
        )
    }
}

/// Replaces the pixels by their residuals for the top predictor everywhere.
fn subtract_top(argb: &mut [u32], width: usize) {
    // From the last pixel to the first, so that predictions still find the
    // original pixels.
    for y in (1..argb.len() / width).rev() {
        let (top, current) = argb[(y - 1) * width..][..2 * width].split_at_mut(width);
        for (pixel, &top) in current.iter_mut().zip(&*top) {
            *pixel = sub_pixels(*pixel, top);
        }
    }
    for x in (1..width).rev() {
        argb[x] = sub_pixels(argb[x], argb[x - 1]);
    }
    argb[0] = sub_pixels(argb[0], BLACK);
}

/// Number of blocks of `1 << bits` pixels needed to cover `size` pixels.
fn blocks(size: usize, bits: u8) -> usize {
    size.div_ceil(1 << bits)
}

/// Chooses a predictor mode among `candidates`, which must be in increasing
/// order, for each block of `1 << bits` by `1 << bits` pixels of `argb`, an
/// image `width` pixels wide, and replaces the pixels by their residuals.
///
/// A single candidate is used for every block without evaluating it.
///
/// Returns the image of the modes, one pixel per block with the mode in the
/// green channel, as the transform stores it.
pub(super) fn apply_predictor_transform(
    argb: &mut Vec<u32>,
    width: usize,
    bits: u8,
    candidates: &[u8],
) -> Vec<u32> {
    debug_assert!(!candidates.is_empty());
    debug_assert!(candidates.windows(2).all(|pair| pair[0] < pair[1]));
    debug_assert!(candidates.iter().all(|&mode| mode < NUM_MODES));
    let height = argb.len() / width;
    let (blocks_x, blocks_y) = (blocks(width, bits), blocks(height, bits));
    let block_size = 1 << bits;

    if candidates == TOP_MODE {
        subtract_top(argb, width);
        return vec![u32::from(TOP_MODE[0]) << 8; blocks_x * blocks_y];
    }

    let pixels: &[u32] = argb;
    let mut channels = [(); 4].map(|()| SymbolCosts::new());
    // The modes are coded too: reusing common ones is cheaper.
    let mut mode_costs = SymbolCosts::new();
    let mut modes = Vec::with_capacity(blocks_x * blocks_y);
    for block_y in 0..blocks_y {
        let rows = block_y * block_size..((block_y + 1) * block_size).min(height);
        for block_x in 0..blocks_x {
            if let [mode] = *candidates {
                modes.push(mode);
                continue;
            }
            let columns = block_x * block_size..((block_x + 1) * block_size).min(width);
            // Every mode codes the same number of values, so costs relative to
            // the total count compare the same.
            let residual_bits = |residual: u32| {
                let [b, g, r, a] = residual.to_le_bytes();
                channels[0].relative_bits(b)
                    + channels[1].relative_bits(g)
                    + channels[2].relative_bits(r)
                    + channels[3].relative_bits(a)
            };

            // The costs of the modes that are not candidates stay unused.
            let mut costs: [f32; NUM_MODES as usize] =
                std::array::from_fn(|mode| mode_costs.bits(mode as u8));
            let all_modes = candidates.len() == usize::from(NUM_MODES);
            for y in rows.clone() {
                for x in columns.clone() {
                    let pos = y * width + x;
                    let pixel = pixels[pos];
                    if y == 0 || x == 0 {
                        // The borders ignore the mode.
                        let bits =
                            residual_bits(sub_pixels(pixel, predict_at(pixels, width, pos, x, 0)));
                        costs.iter_mut().for_each(|cost| *cost += bits);
                        continue;
                    }
                    let [left, top, top_right, top_left] = [
                        pixels[pos - 1],
                        pixels[pos - width],
                        pixels[pos - width + 1],
                        pixels[pos - width - 1],
                    ];
                    if all_modes {
                        // All modes are evaluated in one pass, sharing the
                        // averages they have in common.
                        let predictions = all_predictions(left, top, top_right, top_left);
                        for (cost, prediction) in costs.iter_mut().zip(predictions) {
                            *cost += residual_bits(sub_pixels(pixel, prediction));
                        }
                    } else {
                        for &mode in candidates {
                            let prediction = predict(mode, left, top, top_right, top_left);
                            costs[usize::from(mode)] +=
                                residual_bits(sub_pixels(pixel, prediction));
                        }
                    }
                }
            }
            // The first of equally cheap modes wins.
            let mode = candidates
                .iter()
                .copied()
                .min_by(|&a, &b| costs[usize::from(a)].total_cmp(&costs[usize::from(b)]))
                .unwrap();

            for y in rows.clone() {
                for x in columns.clone() {
                    let pos = y * width + x;
                    let residual = sub_pixels(pixels[pos], predict_at(pixels, width, pos, x, mode));
                    for (costs, value) in channels.iter_mut().zip(residual.to_le_bytes()) {
                        costs.add(std::iter::once(value));
                    }
                }
            }
            channels.iter_mut().for_each(SymbolCosts::update);
            mode_costs.add(std::iter::once(mode));
            mode_costs.update();
            modes.push(mode);
        }
    }

    // Predictions use the original pixels, so the residuals go to a new image.
    let residuals = argb
        .iter()
        .enumerate()
        .map(|(pos, &pixel)| {
            let (x, y) = (pos % width, pos / width);
            let mode = modes[(y >> bits) * blocks_x + (x >> bits)];
            sub_pixels(pixel, predict_at(argb, width, pos, x, mode))
        })
        .collect();
    *argb = residuals;

    // The other channels are left at zero, the cheapest constant.
    modes.into_iter().map(|mode| u32::from(mode) << 8).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inverse transform as the specification describes it, channel by channel.
    fn unpredict(residuals: &[u32], width: usize, bits: u8, modes: &[u32]) -> Vec<u32> {
        let blocks_x = blocks(width, bits);
        let add = |a: u32, b: u32| {
            u32::from_le_bytes(std::array::from_fn(|i| {
                a.to_le_bytes()[i].wrapping_add(b.to_le_bytes()[i])
            }))
        };
        let mut out: Vec<u32> = Vec::with_capacity(residuals.len());
        for (pos, &residual) in residuals.iter().enumerate() {
            let (x, y) = (pos % width, pos / width);
            let mode = (modes[(y >> bits) * blocks_x + (x >> bits)] >> 8) as u8;
            let prediction = if pos == 0 {
                BLACK
            } else if y == 0 {
                out[pos - 1]
            } else if x == 0 {
                out[pos - width]
            } else {
                spec_predict(
                    mode,
                    out[pos - 1],
                    out[pos - width],
                    out[pos - width + 1],
                    out[pos - width - 1],
                )
            };
            out.push(add(residual, prediction));
        }
        out
    }

    /// The predictors written channel by channel, following the specification.
    fn spec_predict(mode: u8, l: u32, t: u32, tr: u32, tl: u32) -> u32 {
        let ch = |p: u32, i: usize| i32::from(p.to_le_bytes()[i]);
        let avg = |a: i32, b: i32| (a + b) / 2;
        let channelwise =
            |f: &dyn Fn(usize) -> i32| u32::from_le_bytes(std::array::from_fn(|i| f(i) as u8));
        match mode {
            0 => BLACK,
            1 => l,
            2 => t,
            3 => tr,
            4 => tl,
            5 => channelwise(&|i| avg(avg(ch(l, i), ch(tr, i)), ch(t, i))),
            6 => channelwise(&|i| avg(ch(l, i), ch(tl, i))),
            7 => channelwise(&|i| avg(ch(l, i), ch(t, i))),
            8 => channelwise(&|i| avg(ch(tl, i), ch(t, i))),
            9 => channelwise(&|i| avg(ch(t, i), ch(tr, i))),
            10 => channelwise(&|i| avg(avg(ch(l, i), ch(tl, i)), avg(ch(t, i), ch(tr, i)))),
            11 => {
                let distance = |p: u32| -> i32 {
                    (0..4)
                        .map(|i| (ch(l, i) + ch(t, i) - ch(tl, i) - ch(p, i)).abs())
                        .sum()
                };
                if distance(l) < distance(t) {
                    l
                } else {
                    t
                }
            }
            12 => channelwise(&|i| (ch(l, i) + ch(t, i) - ch(tl, i)).clamp(0, 255)),
            13 => channelwise(&|i| {
                let a = avg(ch(l, i), ch(t, i));
                (a + (a - ch(tl, i)) / 2).clamp(0, 255)
            }),
            _ => unreachable!(),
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
    fn predictors_match_the_specification() {
        let mut next = pseudo_random(0x1234_5678);
        for _ in 0..20_000 {
            let [l, t, tr, tl] = [next(), next(), next(), next()];
            for mode in 0..NUM_MODES {
                assert_eq!(
                    predict(mode, l, t, tr, tl),
                    spec_predict(mode, l, t, tr, tl),
                    "mode {mode} {l:08x} {t:08x} {tr:08x} {tl:08x}"
                );
            }
        }
    }

    #[test]
    fn all_predictions_match_predict() {
        let mut next = pseudo_random(0x0bad_cafe);
        for _ in 0..20_000 {
            let [l, t, tr, tl] = [next(), next(), next(), next()];
            let all = all_predictions(l, t, tr, tl);
            for mode in 0..NUM_MODES {
                assert_eq!(
                    all[usize::from(mode)],
                    predict(mode, l, t, tr, tl),
                    "mode {mode}"
                );
            }
        }
    }

    #[test]
    fn roundtrip() {
        let mut next = pseudo_random(0x9e37_79b9);
        for (width, height) in [(1, 1), (1, 9), (9, 1), (17, 13), (64, 40)] {
            for bits in [2, 3, 5] {
                // A smooth image with noise, so that different modes win.
                let argb: Vec<u32> = (0..width * height)
                    .map(|pos| {
                        let (x, y) = ((pos % width) as u32, (pos / width) as u32);
                        let smooth = ((x * 3 + y * 5) & 0xff) * 0x0101_0101;
                        smooth ^ (next() & 0x0303_0303)
                    })
                    .collect();
                for candidates in [ALL_MODES, COMMON_MODES, TOP_MODE, &[3, 13]] {
                    let mut residuals = argb.clone();
                    let modes = apply_predictor_transform(&mut residuals, width, bits, candidates);
                    assert_eq!(modes.len(), blocks(width, bits) * blocks(height, bits));
                    assert!(modes.iter().all(|&m| {
                        m & 0xffff_00ff == 0 && candidates.contains(&((m >> 8) as u8))
                    }));
                    assert_eq!(unpredict(&residuals, width, bits, &modes), argb);
                }
            }
        }
    }

    #[test]
    fn modes_follow_the_image() {
        // Random vertical stripes are predicted exactly only from the pixel
        // above, so every residual outside the first row is zero.
        let width = 32;
        let mut next = pseudo_random(0x2545_f491);
        let columns: Vec<u32> = (0..width).map(|_| next()).collect();
        let argb: Vec<u32> = (0..width * 32).map(|pos| columns[pos % width]).collect();
        for candidates in [ALL_MODES, COMMON_MODES] {
            let mut residuals = argb.clone();
            apply_predictor_transform(&mut residuals, width, 3, candidates);
            assert!(residuals[width..].iter().all(|&r| r == 0));
        }
    }

    #[test]
    fn all_modes_lists_every_mode() {
        assert!(ALL_MODES.iter().copied().eq(0..NUM_MODES));
    }
}
