use std::collections::BinaryHeap;
use std::io::{self, Write};

use super::BitWriter;
use crate::lossless::{CODE_LENGTH_CODES, CODE_LENGTH_CODE_ORDER};

/// Maximum length of a code in a prefix code.
const MAX_CODE_LENGTH: u8 = 15;
/// Maximum length of a code in the code length code.
const MAX_CODE_LENGTH_CODE_LENGTH: u8 = 7;
/// Length repeated by code 16 before any non-zero code length is written.
const DEFAULT_CODE_LENGTH: u8 = 8;

/// Writes a simple prefix code with a single symbol, which costs no bits to use.
pub(crate) fn write_single_entry_huffman_tree<W: Write>(
    w: &mut BitWriter<W>,
    symbol: u8,
) -> io::Result<()> {
    write_simple_code(w, &[symbol])
}

/// Writes a simple prefix code with one or two symbols.
///
/// Two symbols must be in increasing order: the smaller one gets code 0. Decoders
/// disagree on whether code 0 goes to the first symbol read or to the smaller
/// one, so sorting keeps them consistent.
fn write_simple_code<W: Write>(w: &mut BitWriter<W>, symbols: &[u8]) -> io::Result<()> {
    debug_assert!(matches!(symbols.len(), 1 | 2));
    debug_assert!(symbols.windows(2).all(|s| s[0] < s[1]));

    w.write_bits(1, 1)?; // simple code
    w.write_bits(symbols.len() as u64 - 1, 1)?;
    if symbols[0] <= 1 {
        w.write_bits(0, 1)?;
        w.write_bits(u64::from(symbols[0]), 1)?;
    } else {
        w.write_bits(1, 1)?;
        w.write_bits(u64::from(symbols[0]), 8)?;
    }
    if let Some(&second) = symbols.get(1) {
        w.write_bits(u64::from(second), 8)?;
    }
    Ok(())
}

/// How a prefix code is transmitted.
enum Transmission {
    /// A simple code with one or two symbols, in increasing order.
    Simple { symbols: [u8; 2], count: usize },
    /// A normal code, as code length code tokens.
    Normal(Vec<CodeLengthToken>),
}

impl Transmission {
    /// Size in bits of the transmitted code (not of the symbols it encodes).
    fn cost(&self) -> u64 {
        match self {
            Self::Simple { symbols, count } => {
                let first = if symbols[0] <= 1 { 1 } else { 8 };
                let second = if *count == 2 { 8 } else { 0 };
                3 + first + second
            }
            Self::Normal(tokens) => best_code_length_code(tokens).cost,
        }
    }

    fn write<W: Write>(&self, w: &mut BitWriter<W>) -> io::Result<()> {
        match self {
            Self::Simple { symbols, count } => write_simple_code(w, &symbols[..*count]),
            Self::Normal(tokens) => best_code_length_code(tokens).write(w),
        }
    }
}

/// Builds a prefix code for `frequencies` and decides how to transmit it.
///
/// On return `lengths` and `codes` hold the code of every symbol, as the decoder
/// will reconstruct it. When at most one symbol is used, all lengths are zero:
/// that symbol costs no bits.
fn build_code(frequencies: &[u32], lengths: &mut [u8], codes: &mut [u16]) -> Transmission {
    assert_eq!(frequencies.len(), lengths.len());
    assert_eq!(frequencies.len(), codes.len());
    lengths.fill(0);
    codes.fill(0);

    let mut used_symbols = (0..frequencies.len()).filter(|&s| frequencies[s] > 0);
    let first = used_symbols.next();
    let second = used_symbols.next();
    let more = used_symbols.next().is_some();

    match (first, second) {
        // Decoders reject a code without symbols, so write one that is never used.
        (None, _) => Transmission::Simple {
            symbols: [0, 0],
            count: 1,
        },
        (Some(a), None) if a < 256 => Transmission::Simple {
            symbols: [a as u8, 0],
            count: 1,
        },
        (Some(a), Some(b)) if !more && b < 256 => {
            lengths[a] = 1;
            lengths[b] = 1;
            codes[a] = 0;
            codes[b] = 1;
            Transmission::Simple {
                symbols: [a as u8, b as u8],
                count: 2,
            }
        }
        (Some(a), None) => {
            // A single symbol above 255 needs a normal code. With only one
            // non-zero code length the decoder reads it with no bits.
            lengths[a] = 1;
            let tokens = tokenize_code_lengths(lengths);
            lengths[a] = 0;
            Transmission::Normal(tokens)
        }
        _ => {
            let built = build_huffman_tree(frequencies, lengths, codes, MAX_CODE_LENGTH);
            debug_assert!(built);
            Transmission::Normal(tokenize_code_lengths(lengths))
        }
    }
}

/// Builds a prefix code for `frequencies` and writes it to the bitstream.
///
/// On return `lengths` and `codes` hold the code of every symbol, as the decoder
/// will reconstruct it. When at most one symbol is used, all lengths are zero:
/// that symbol costs no bits.
pub(crate) fn write_huffman_tree<W: Write>(
    w: &mut BitWriter<W>,
    frequencies: &[u32],
    lengths: &mut [u8],
    codes: &mut [u16],
) -> io::Result<()> {
    build_code(frequencies, lengths, codes).write(w)
}

/// Returns the exact size in bits of the prefix code `write_huffman_tree`
/// would write for `frequencies`, plus the size of the symbols it encodes.
pub(crate) fn huffman_cost(frequencies: &[u32]) -> u64 {
    let mut lengths = vec![0u8; frequencies.len()];
    let mut codes = vec![0u16; frequencies.len()];
    let transmission = build_code(frequencies, &mut lengths, &mut codes);
    let symbols: u64 = frequencies
        .iter()
        .zip(&lengths)
        .map(|(&f, &l)| u64::from(f) * u64::from(l))
        .sum();
    transmission.cost() + symbols
}

/// One symbol of the code length code, with the value of its extra bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CodeLengthToken {
    /// 0..=15 is a literal code length, 16 repeats the previous non-zero
    /// length 3..=6 times, 17 and 18 write 3..=10 and 11..=138 zeros.
    code: u8,
    extra_value: u8,
}

impl CodeLengthToken {
    const fn literal(length: u8) -> Self {
        Self {
            code: length,
            extra_value: 0,
        }
    }

    const fn extra_bits(self) -> u8 {
        match self.code {
            16 => 2,
            17 => 3,
            18 => 7,
            _ => 0,
        }
    }

    /// Whether the token only writes zero lengths.
    const fn is_zero(self) -> bool {
        matches!(self.code, 0 | 17 | 18)
    }
}

/// Encodes code lengths as code length code tokens, using the repeat codes
/// for runs of equal lengths.
fn tokenize_code_lengths(lengths: &[u8]) -> Vec<CodeLengthToken> {
    let mut tokens = Vec::new();
    let mut previous_non_zero = DEFAULT_CODE_LENGTH;
    let mut i = 0;
    while i < lengths.len() {
        let length = lengths[i];
        let run = lengths[i..].iter().take_while(|&&l| l == length).count();
        i += run;

        let mut remaining = run;
        if length == 0 {
            while remaining > 0 {
                if remaining < 3 {
                    tokens.extend(std::iter::repeat(CodeLengthToken::literal(0)).take(remaining));
                    break;
                } else if remaining <= 10 {
                    tokens.push(CodeLengthToken {
                        code: 17,
                        extra_value: (remaining - 3) as u8,
                    });
                    break;
                }
                let repeat = remaining.min(138);
                tokens.push(CodeLengthToken {
                    code: 18,
                    extra_value: (repeat - 11) as u8,
                });
                remaining -= repeat;
            }
        } else {
            if length != previous_non_zero {
                tokens.push(CodeLengthToken::literal(length));
                remaining -= 1;
                previous_non_zero = length;
            }
            while remaining > 0 {
                if remaining < 3 {
                    tokens.extend(
                        std::iter::repeat(CodeLengthToken::literal(length)).take(remaining),
                    );
                    break;
                }
                let repeat = remaining.min(6);
                tokens.push(CodeLengthToken {
                    code: 16,
                    extra_value: (repeat - 3) as u8,
                });
                remaining -= repeat;
            }
        }
    }
    tokens
}

/// A code length code built for a sequence of tokens, ready to be written.
struct CodeLengthCode<'a> {
    tokens: &'a [CodeLengthToken],
    /// Whether the number of tokens is written explicitly (`max_symbol`), so
    /// that trailing zero lengths can be omitted.
    write_token_count: bool,
    /// Code lengths as transmitted in the header.
    header_lengths: [u8; CODE_LENGTH_CODES],
    /// Code lengths and codes used to write the tokens. They differ from
    /// `header_lengths` only for a single-symbol code, which uses no bits.
    lengths: [u8; CODE_LENGTH_CODES],
    codes: [u16; CODE_LENGTH_CODES],
    /// Number of entries of `header_lengths` written, in `CODE_LENGTH_CODE_ORDER`.
    num_code_lengths: usize,
    /// Total size in bits of the written code.
    cost: u64,
}

impl<'a> CodeLengthCode<'a> {
    fn new(tokens: &'a [CodeLengthToken], write_token_count: bool) -> Self {
        let mut frequencies = [0u32; CODE_LENGTH_CODES];
        for token in tokens {
            frequencies[usize::from(token.code)] += 1;
        }
        let mut lengths = [0u8; CODE_LENGTH_CODES];
        let mut codes = [0u16; CODE_LENGTH_CODES];
        let mut header_lengths = [0u8; CODE_LENGTH_CODES];
        if build_huffman_tree(
            &frequencies,
            &mut lengths,
            &mut codes,
            MAX_CODE_LENGTH_CODE_LENGTH,
        ) {
            header_lengths = lengths;
        } else if let Some(code) = frequencies.iter().position(|&f| f > 0) {
            header_lengths[code] = 1;
        }

        let num_code_lengths = CODE_LENGTH_CODE_ORDER
            .iter()
            .rposition(|&code| header_lengths[code] != 0)
            .map_or(0, |i| i + 1)
            .max(4);

        let mut cost = 1 + 4 + 3 * num_code_lengths as u64 + 1;
        if write_token_count {
            cost += 3 + 2 * u64::from(token_count_bit_pairs(tokens.len()));
        }
        for token in tokens {
            cost += u64::from(lengths[usize::from(token.code)] + token.extra_bits());
        }

        Self {
            tokens,
            write_token_count,
            header_lengths,
            lengths,
            codes,
            num_code_lengths,
            cost,
        }
    }

    fn write<W: Write>(&self, w: &mut BitWriter<W>) -> io::Result<()> {
        w.write_bits(0, 1)?; // normal code
        w.write_bits(self.num_code_lengths as u64 - 4, 4)?;
        for &code in &CODE_LENGTH_CODE_ORDER[..self.num_code_lengths] {
            w.write_bits(u64::from(self.header_lengths[code]), 3)?;
        }

        if self.write_token_count {
            let bit_pairs = token_count_bit_pairs(self.tokens.len());
            w.write_bits(1, 1)?;
            w.write_bits(u64::from(bit_pairs) - 1, 3)?;
            w.write_bits(self.tokens.len() as u64 - 2, 2 * bit_pairs)?;
        } else {
            w.write_bits(0, 1)?;
        }

        for token in self.tokens {
            let code = usize::from(token.code);
            w.write_bits(u64::from(self.codes[code]), self.lengths[code])?;
            w.write_bits(u64::from(token.extra_value), token.extra_bits())?;
        }
        Ok(())
    }
}

/// Number of bit pairs used to write a token count of `count` (at least 2).
fn token_count_bit_pairs(count: usize) -> u8 {
    debug_assert!(count >= 2);
    let value = count - 2;
    let bits = usize::BITS - value.leading_zeros();
    (bits.div_ceil(2) as u8).max(1)
}

/// Builds the code length code for `tokens`, choosing whether to write the
/// token count so that trailing zero lengths can be omitted.
fn best_code_length_code(tokens: &[CodeLengthToken]) -> CodeLengthCode<'_> {
    let full = CodeLengthCode::new(tokens, false);

    let trimmed_count = tokens
        .iter()
        .rposition(|t| !t.is_zero())
        .map_or(0, |i| i + 1);
    if trimmed_count >= 2 && trimmed_count < tokens.len() {
        let trimmed = CodeLengthCode::new(&tokens[..trimmed_count], true);
        if trimmed.cost < full.cost {
            return trimmed;
        }
    }
    full
}

fn build_huffman_tree(
    frequencies: &[u32],
    lengths: &mut [u8],
    codes: &mut [u16],
    length_limit: u8,
) -> bool {
    assert_eq!(frequencies.len(), lengths.len());
    assert_eq!(frequencies.len(), codes.len());

    if frequencies.iter().filter(|&&f| f > 0).count() <= 1 {
        lengths.fill(0);
        codes.fill(0);
        return false;
    }

    #[derive(Eq, PartialEq, Copy, Clone, Debug)]
    struct Item(u32, u16);
    impl Ord for Item {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            other.0.cmp(&self.0)
        }
    }
    impl PartialOrd for Item {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    // Build a huffman tree
    let mut internal_nodes = Vec::new();
    let mut nodes = BinaryHeap::from_iter(
        frequencies
            .iter()
            .enumerate()
            .filter(|(_, &frequency)| frequency > 0)
            .map(|(i, &frequency)| Item(frequency, i as u16)),
    );
    while nodes.len() > 1 {
        let Item(frequency1, index1) = nodes.pop().unwrap();
        let mut root = nodes.peek_mut().unwrap();
        internal_nodes.push((index1, root.1));
        *root = Item(
            frequency1 + root.0,
            internal_nodes.len() as u16 + frequencies.len() as u16 - 1,
        );
    }

    // Walk the tree to assign code lengths
    lengths.fill(0);
    let mut stack = Vec::new();
    stack.push((nodes.pop().unwrap().1, 0));
    while let Some((node, depth)) = stack.pop() {
        let node = node as usize;
        if node < frequencies.len() {
            lengths[node] = depth as u8;
        } else {
            let (left, right) = internal_nodes[node - frequencies.len()];
            stack.push((left, depth + 1));
            stack.push((right, depth + 1));
        }
    }

    // Limit the codes to length length_limit
    let mut max_length = 0;
    for &length in lengths.iter() {
        max_length = max_length.max(length);
    }
    if max_length > length_limit {
        let mut counts = [0u32; 16];
        for &length in lengths.iter() {
            counts[length.min(length_limit) as usize] += 1;
        }

        let mut total = 0;
        for (i, count) in counts
            .iter()
            .enumerate()
            .skip(1)
            .take(length_limit as usize)
        {
            total += count << (length_limit as usize - i);
        }

        while total > 1u32 << length_limit {
            let mut i = length_limit as usize - 1;
            while counts[i] == 0 {
                i -= 1;
            }
            counts[i] -= 1;
            counts[length_limit as usize] -= 1;
            counts[i + 1] += 2;
            total -= 1;
        }

        // assign new lengths
        let mut len = length_limit;
        let mut indexes = frequencies.iter().copied().enumerate().collect::<Vec<_>>();
        indexes.sort_by_key(|&(_, frequency)| frequency);
        for &(i, frequency) in &indexes {
            if frequency > 0 {
                while counts[len as usize] == 0 {
                    len -= 1;
                }
                lengths[i] = len;
                counts[len as usize] -= 1;
            }
        }
    }

    // Assign codes
    codes.fill(0);
    let mut code = 0u32;
    for len in 1..=length_limit {
        for (i, &length) in lengths.iter().enumerate() {
            if length == len {
                codes[i] = (code as u16).reverse_bits() >> (16 - len);
                code += 1;
            }
        }
        code <<= 1;
    }
    assert_eq!(code, 2 << length_limit);

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// LSB-first bit reader, as used by the WebP lossless bitstream.
    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl BitReader<'_> {
        fn read(&mut self, nbits: u32) -> usize {
            let mut value = 0;
            for i in 0..nbits {
                let bit = (self.data[self.pos / 8] >> (self.pos % 8)) & 1;
                value |= usize::from(bit) << i;
                self.pos += 1;
            }
            value
        }
    }

    /// Canonical codes for `lengths`, most significant bit first.
    fn canonical_codes(lengths: &[u8]) -> Vec<usize> {
        let mut count = [0usize; 16];
        for &l in lengths {
            count[usize::from(l)] += 1;
        }
        count[0] = 0;
        let mut next = [0usize; 16];
        for len in 1..16 {
            next[len] = (next[len - 1] + count[len - 1]) << 1;
        }
        lengths
            .iter()
            .map(|&l| {
                let code = next[usize::from(l)];
                next[usize::from(l)] += 1;
                code
            })
            .collect()
    }

    /// Reads one symbol of the prefix code with the given `lengths`.
    fn read_symbol(r: &mut BitReader<'_>, lengths: &[u8]) -> usize {
        let used: Vec<usize> = (0..lengths.len()).filter(|&s| lengths[s] > 0).collect();
        if used.len() == 1 {
            return used[0];
        }
        let codes = canonical_codes(lengths);
        let mut code = 0;
        for len in 1..=15 {
            code = (code << 1) | r.read(1);
            if let Some(&s) = used
                .iter()
                .find(|&&s| lengths[s] == len && codes[s] == code)
            {
                return s;
            }
        }
        panic!("invalid code");
    }

    /// Reads a prefix code as the specification describes it and returns the
    /// code length of every symbol.
    fn read_code(r: &mut BitReader<'_>, alphabet_size: usize) -> Vec<u8> {
        let mut lengths = vec![0u8; alphabet_size];
        if r.read(1) == 1 {
            let num_symbols = r.read(1) + 1;
            let first_bits = if r.read(1) == 1 { 8 } else { 1 };
            lengths[r.read(first_bits)] = 1;
            if num_symbols == 2 {
                lengths[r.read(8)] = 1;
            }
            return lengths;
        }

        let num_code_lengths = r.read(4) + 4;
        let mut code_length_lengths = [0u8; CODE_LENGTH_CODES];
        for &code in &CODE_LENGTH_CODE_ORDER[..num_code_lengths] {
            code_length_lengths[code] = r.read(3) as u8;
        }
        let mut max_symbol = if r.read(1) == 1 {
            let nbits = 2 + 2 * r.read(3);
            2 + r.read(nbits as u32)
        } else {
            alphabet_size
        };

        let mut symbol = 0;
        let mut previous_non_zero = DEFAULT_CODE_LENGTH;
        while symbol < alphabet_size && max_symbol > 0 {
            max_symbol -= 1;
            let (length, repeat) = match read_symbol(r, &code_length_lengths) {
                code @ 0..=15 => (code as u8, 1),
                16 => (previous_non_zero, 3 + r.read(2)),
                17 => (0, 3 + r.read(3)),
                18 => (0, 11 + r.read(7)),
                _ => unreachable!(),
            };
            assert!(symbol + repeat <= alphabet_size);
            lengths[symbol..symbol + repeat].fill(length);
            symbol += repeat;
            if length != 0 {
                previous_non_zero = length;
            }
        }
        lengths
    }

    /// Writes a code for `frequencies` followed by every used symbol, then
    /// checks that both read back correctly. Returns the size in bits of the code.
    fn roundtrip(frequencies: &[u32]) -> usize {
        let n = frequencies.len();
        let mut lengths = vec![0u8; n];
        let mut codes = vec![0u16; n];
        let used: Vec<usize> = (0..n).filter(|&s| frequencies[s] > 0).collect();

        let mut data = Vec::new();
        let mut w = BitWriter {
            writer: &mut data,
            buffer: 0,
            nbits: 0,
        };
        write_huffman_tree(&mut w, frequencies, &mut lengths, &mut codes).unwrap();
        for &s in &used {
            w.write_bits(u64::from(codes[s]), lengths[s]).unwrap();
        }
        let total_bits = w.writer.len() * 8 + w.nbits as usize;
        let code_bits = total_bits - used.iter().map(|&s| usize::from(lengths[s])).sum::<usize>();
        w.flush().unwrap();

        // The cost estimate must match what is written, with each symbol
        // repeated as many times as its frequency.
        let symbol_bits: u64 = used
            .iter()
            .map(|&s| u64::from(frequencies[s]) * u64::from(lengths[s]))
            .sum();
        assert_eq!(huffman_cost(frequencies), code_bits as u64 + symbol_bits);

        let mut r = BitReader {
            data: &data,
            pos: 0,
        };
        let read_lengths = read_code(&mut r, n);
        if used.len() > 1 {
            assert_eq!(read_lengths, lengths);
        }
        for &s in &used {
            assert_eq!(read_symbol(&mut r, &read_lengths), s);
        }
        code_bits
    }

    /// Deterministic pseudo-random numbers.
    fn xorshift(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    fn with_symbols(n: usize, symbols: &[usize]) -> Vec<u32> {
        let mut frequencies = vec![0; n];
        for (i, &s) in symbols.iter().enumerate() {
            frequencies[s] = 10 + i as u32;
        }
        frequencies
    }

    #[test]
    fn simple_codes() {
        for n in [40, 256, 280] {
            roundtrip(&vec![0; n]);
            for s in [0, 1, 2, 39] {
                roundtrip(&with_symbols(n, &[s]));
            }
            roundtrip(&with_symbols(n, &[0, 1]));
            roundtrip(&with_symbols(n, &[1, 39]));
            roundtrip(&with_symbols(n, &[39, 3]));
        }
        roundtrip(&with_symbols(256, &[254, 255]));
    }

    #[test]
    fn symbols_above_255_use_normal_code() {
        roundtrip(&with_symbols(280, &[256]));
        roundtrip(&with_symbols(280, &[279]));
        roundtrip(&with_symbols(280, &[3, 270]));
        roundtrip(&with_symbols(280 + 2048, &[2000]));
    }

    #[test]
    fn random_codes() {
        let mut state = 0x9e37_79b9;
        for n in [40, 256, 280, 280 + 2048] {
            for density in [2, 4, 16, 64, 256] {
                // Keep the sum of frequencies within u32, as it is for real images.
                for skew in [0, 1, 8, 16] {
                    let frequencies: Vec<u32> = (0..n)
                        .map(|_| {
                            if xorshift(&mut state) % density as u32 != 0 {
                                return 0;
                            }
                            let shift = xorshift(&mut state) % (skew + 1);
                            1 + ((xorshift(&mut state) % 8) << shift)
                        })
                        .collect();
                    roundtrip(&frequencies);
                }
            }
        }
    }

    #[test]
    fn length_limit() {
        // Fibonacci frequencies give an unbounded Huffman tree 29 levels deep,
        // which must be limited to 15.
        let mut frequencies = vec![0u32; 256];
        let (mut a, mut b) = (1, 1);
        for f in frequencies.iter_mut().skip(100).take(30) {
            *f = a;
            (a, b) = (b, a + b);
        }
        roundtrip(&frequencies);
    }

    #[test]
    fn uniform_and_sparse_tails() {
        // Equal frequencies give long runs of equal lengths (code 16).
        roundtrip(&[1; 256]);
        roundtrip(&[5; 280]);
        // Dense head and empty tail: trailing zeros are omitted with max_symbol.
        let mut frequencies = vec![0; 280 + 2048];
        frequencies[..50].fill(3);
        frequencies[7] = 1000;
        roundtrip(&frequencies);
        // Empty head: long zero runs (code 18) before the used symbols.
        let mut frequencies = vec![0; 280];
        frequencies[200..].fill(2);
        roundtrip(&frequencies);
    }

    #[test]
    fn omitting_trailing_zeros_is_cheaper() {
        let mut frequencies = vec![0u32; 280 + 2048];
        frequencies[..30]
            .iter_mut()
            .enumerate()
            .for_each(|(i, f)| *f = i as u32 + 1);
        let with_tail = roundtrip(&frequencies);
        let without_tail = roundtrip(&frequencies[..30]);
        // Writing the token count costs a few bits, but the zero tail costs more.
        assert!(
            with_tail < without_tail + 20,
            "{with_tail} vs {without_tail}"
        );
    }

    #[test]
    fn code_length_tokens_expand_to_lengths() {
        let mut state = 12345;
        let mut cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![8; 20],
            vec![0; 300],
            vec![3, 3, 3, 0, 0, 3, 3, 3, 3, 3, 3, 3, 3],
            [vec![5; 7], vec![0; 139], vec![5; 2], vec![0; 11]].concat(),
        ];
        for _ in 0..200 {
            let mut lengths = Vec::new();
            while lengths.len() < 300 {
                let length = (xorshift(&mut state) % 16) as u8;
                let run = 1 + xorshift(&mut state) as usize % 40;
                lengths.extend(std::iter::repeat(length).take(run));
            }
            cases.push(lengths);
        }

        for lengths in cases {
            let mut expanded = Vec::new();
            let mut previous_non_zero = DEFAULT_CODE_LENGTH;
            for token in tokenize_code_lengths(&lengths) {
                assert!(token.extra_value < 1 << token.extra_bits());
                let (length, repeat) = match token.code {
                    0..=15 => (token.code, 1),
                    16 => (previous_non_zero, 3 + usize::from(token.extra_value)),
                    17 => (0, 3 + usize::from(token.extra_value)),
                    18 => (0, 11 + usize::from(token.extra_value)),
                    _ => unreachable!(),
                };
                expanded.extend(std::iter::repeat(length).take(repeat));
                if length != 0 {
                    previous_non_zero = length;
                }
            }
            assert_eq!(expanded, lengths);
        }
    }
}
