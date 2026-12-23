//! The byte forms of EBML (RFC 8794): an id, a size and a value.

/// The id bytes as they stand in the file (the length mark is part of the id).
pub fn id(o: &mut Vec<u8>, id: u32) {
    let b = id.to_be_bytes();
    o.extend_from_slice(&b[(id.leading_zeros() / 8) as usize..]);
}

/// A size in the fewest bytes. All ones means "unknown", so each length holds one value less.
pub fn size(o: &mut Vec<u8>, n: u64) {
    let len = (1..8).find(|l| n < (1 << (7 * l)) - 1).unwrap_or(8);
    let v = n | 1 << (7 * len);
    o.extend_from_slice(&v.to_be_bytes()[8 - len..]);
}

/// A size in 8 bytes, for a value that is filled in later.
pub fn size8(n: u64) -> [u8; 8] {
    (n | 1 << 56).to_be_bytes()
}

pub const UNKNOWN: [u8; 8] = [0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];

pub fn bytes(o: &mut Vec<u8>, i: u32, v: &[u8]) {
    id(o, i);
    size(o, v.len() as u64);
    o.extend_from_slice(v);
}

pub fn uint(o: &mut Vec<u8>, i: u32, v: u64) {
    let b = v.to_be_bytes();
    bytes(o, i, &b[(v.leading_zeros() as usize / 8).min(7)..]);
}

pub fn int(o: &mut Vec<u8>, i: u32, v: i64) {
    let b = v.to_be_bytes();
    let n = (1..8)
        .find(|n| (-(1i64 << (8 * n - 1))..1i64 << (8 * n - 1)).contains(&v))
        .unwrap_or(8);
    bytes(o, i, &b[8 - n..]);
}

pub fn float(o: &mut Vec<u8>, i: u32, v: f64) {
    bytes(o, i, &v.to_be_bytes());
}

pub fn text(o: &mut Vec<u8>, i: u32, v: &str) {
    bytes(o, i, v.as_bytes());
}

/// An element that holds others.
pub fn master(o: &mut Vec<u8>, i: u32, fill: impl FnOnce(&mut Vec<u8>)) {
    let mut b = Vec::new();
    fill(&mut b);
    bytes(o, i, &b);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn made(f: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut o = Vec::new();
        f(&mut o);
        o
    }

    #[test]
    fn sizes_step_up_before_the_unknown_value() {
        assert_eq!(made(|o| size(o, 126)), [0xFE]);
        assert_eq!(made(|o| size(o, 127)), [0x40, 0x7F]);
        assert_eq!(made(|o| size(o, 16_382)), [0x7F, 0xFE]);
        assert_eq!(made(|o| size(o, 16_383)), [0x20, 0x3F, 0xFF]);
    }

    #[test]
    fn numbers_take_the_fewest_bytes() {
        assert_eq!(made(|o| uint(o, 0xD7, 0)), [0xD7, 0x81, 0]);
        assert_eq!(made(|o| uint(o, 0xD7, 256)), [0xD7, 0x82, 1, 0]);
        assert_eq!(made(|o| int(o, 0xFB, -1)), [0xFB, 0x81, 0xFF]);
        assert_eq!(made(|o| int(o, 0xFB, 128)), [0xFB, 0x82, 0, 0x80]);
        assert_eq!(made(|o| int(o, 0xFB, -129)), [0xFB, 0x82, 0xFF, 0x7F]);
        assert_eq!(made(|o| id(o, 0x1A45DFA3)), [0x1A, 0x45, 0xDF, 0xA3]);
    }
}
