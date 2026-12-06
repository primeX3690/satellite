//! NB-IoT-over-LEO frame codec (byte-identical to sat_iot/stack.py): 1 B type/flags, 2 B device id, 1 B seq,
//! optional 1 B fragment field, payload, 4 B truncated HMAC-SHA256 over header|payload|frame-counter.
#![forbid(unsafe_code)]

use crate::sha256::hmac_sha256;

pub const VER: u8 = 1;
pub const F_FRAG: u8 = 1;
pub const TAG_LEN: usize = 4;
pub const MTU_PAYLOAD: usize = 40;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NbError {
    Range,
    Mtu,
    Short,
    Version,
    Auth,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub ftype: u8,
    pub dev: u16,
    pub seq: u8,
    pub payload: Vec<u8>,
    pub flags: u8,
    pub frag_idx: u8,
    pub frag_total: u8,
}

pub(crate) fn header(f: &Frame) -> Result<Vec<u8>, NbError> {
    if f.ftype > 3 || f.flags > 15 {
        return Err(NbError::Range);
    }
    let fl = f.flags | if f.frag_total > 1 { F_FRAG } else { 0 };
    let mut h = vec![(VER << 6) | (f.ftype << 4) | fl, (f.dev >> 8) as u8, (f.dev & 0xFF) as u8, f.seq];
    if fl & F_FRAG != 0 {
        if f.frag_total > 16 || f.frag_idx >= f.frag_total {
            return Err(NbError::Range);
        }
        h.push((f.frag_idx << 4) | (f.frag_total - 1));
    }
    Ok(h)
}

fn tag(key: &[u8], body: &[u8], counter: u32) -> [u8; TAG_LEN] {
    let mut m = body.to_vec();
    m.extend_from_slice(&counter.to_be_bytes());
    let d = hmac_sha256(key, &m);
    [d[0], d[1], d[2], d[3]]
}

pub fn encode(f: &Frame, key: &[u8], counter: u32) -> Result<Vec<u8>, NbError> {
    if f.payload.len() > MTU_PAYLOAD {
        return Err(NbError::Mtu);
    }
    let mut body = header(f)?;
    body.extend_from_slice(&f.payload);
    let t = tag(key, &body, counter);
    body.extend_from_slice(&t);
    Ok(body)
}

/// Finds the frame counter inside (last, last+window]; replays and forgeries fail with `Auth`.
pub fn decode(raw: &[u8], key: &[u8], last_counter: u32, window: u32) -> Result<(Frame, u32), NbError> {
    if raw.len() < 4 + TAG_LEN {
        return Err(NbError::Short);
    }
    if raw[0] >> 6 != VER {
        return Err(NbError::Version);
    }
    let fl = raw[0] & 0x0F;
    let hl = if fl & F_FRAG != 0 { 5 } else { 4 };
    if raw.len() < hl + TAG_LEN {
        return Err(NbError::Short);
    }
    let (body, rx) = raw.split_at(raw.len() - TAG_LEN);
    for c in last_counter.wrapping_add(1)..=last_counter.saturating_add(window) {
        let t = tag(key, body, c);
        let diff = t.iter().zip(rx).fold(0u8, |a, (x, y)| a | (x ^ y));        // constant-time compare
        if diff == 0 {
            let (fidx, ftot) = if fl & F_FRAG != 0 { (raw[4] >> 4, (raw[4] & 0x0F) + 1) } else { (0, 1) };
            return Ok((Frame { ftype: (raw[0] >> 4) & 3, dev: u16::from_be_bytes([raw[1], raw[2]]), seq: raw[3], payload: body[hl..].to_vec(),
                               flags: fl & !F_FRAG, frag_idx: fidx, frag_total: ftot }, c));
        }
    }
    Err(NbError::Auth)
}

// ---- varint / zig-zag (shared wire primitives with the telemetry codec)
pub fn zigzag(n: i64) -> u64 {
    ((n << 1) ^ (n >> 63)) as u64
}

pub fn unzigzag(u: u64) -> i64 {
    ((u >> 1) as i64) ^ -((u & 1) as i64)
}

pub fn put_varint(buf: &mut Vec<u8>, mut u: u64) {
    while u >= 0x80 {
        buf.push((u & 0x7F) as u8 | 0x80);
        u >>= 7;
    }
    buf.push(u as u8);
}

pub fn get_varint(b: &[u8], mut i: usize) -> Option<(u64, usize)> {
    let (mut u, mut shift) = (0u64, 0u32);
    loop {
        let x = *b.get(i)?;
        i += 1;
        if shift > 63 {
            return None;
        }
        u |= ((x & 0x7F) as u64) << shift;
        if x & 0x80 == 0 {
            return Some((u, i));
        }
        shift += 7;
    }
}
