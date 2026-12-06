//! Confidential + authenticated NB-IoT frames: ChaCha20-Poly1305 (RFC 8439), HKDF-SHA256 key derivation and epoch rekeying.
//! Wire-compatible with `sat_iot/aead.py` (same header = AAD, same 12-byte nonce, 8-byte truncated tag, same key hierarchy).
//! `std` only, no dependencies; constant-time tag comparison.
//!
//! STATUS: written without a Rust toolchain available - never compiled or run. The Poly1305/ChaCha20 limb arithmetic was mirrored
//! line-by-line in Python and matched the `cryptography` library; `tests/aead_tests.rs` carries golden vectors generated from the
//! Python implementation. If a golden vector fails, the Rust code (not the vector) is wrong.
//!
//! Nonce (12 B): 0x00 | direction | dev(2, BE) | counter(4, BE) | epoch(2, BE) | 0x00 0x00.
//! Device key:   HKDF-SHA256(salt = none, IKM = master, info = "opc-nb/dev/" dev(2,BE) [+ "/e" epoch(2,BE) when epoch > 0]), 32 bytes.
#![forbid(unsafe_code)]

use crate::nbstack::{header, Frame, NbError, F_FRAG, MTU_PAYLOAD, VER};
use crate::sha256::hmac_sha256;
use std::collections::HashMap;

pub const AEAD_TAG_LEN: usize = 8;
pub const UPLINK: u8 = 0;
pub const DOWNLINK: u8 = 1;
pub const COUNTER_MAX: u32 = u32::MAX;
pub const MAX_EPOCH: u16 = u16::MAX;

// ------------------------------------------------------------------------------------------------------- ChaCha20
#[inline]
fn quarter(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(7);
}

#[inline]
fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

pub fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut st = [0u32; 16];
    st[0] = 0x6170_7865;
    st[1] = 0x3320_646e;
    st[2] = 0x7962_2d32;
    st[3] = 0x6b20_6574;
    for i in 0..8 {
        st[4 + i] = le32(&key[4 * i..4 * i + 4]);
    }
    st[12] = counter;
    for i in 0..3 {
        st[13 + i] = le32(&nonce[4 * i..4 * i + 4]);
    }
    let mut w = st;
    for _ in 0..10 {
        quarter(&mut w, 0, 4, 8, 12);
        quarter(&mut w, 1, 5, 9, 13);
        quarter(&mut w, 2, 6, 10, 14);
        quarter(&mut w, 3, 7, 11, 15);
        quarter(&mut w, 0, 5, 10, 15);
        quarter(&mut w, 1, 6, 11, 12);
        quarter(&mut w, 2, 7, 8, 13);
        quarter(&mut w, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[4 * i..4 * i + 4].copy_from_slice(&w[i].wrapping_add(st[i]).to_le_bytes());
    }
    out
}

/// XORs `data` with the ChaCha20 keystream starting at block `counter` (RFC 8439 section 2.4).
pub fn chacha20_xor(key: &[u8; 32], counter: u32, nonce: &[u8; 12], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for (i, chunk) in data.chunks(64).enumerate() {
        let ks = chacha20_block(key, counter.wrapping_add(i as u32), nonce);
        for (j, b) in chunk.iter().enumerate() {
            out.push(b ^ ks[j]);
        }
    }
    out
}

// ------------------------------------------------------------------------------------------------------- Poly1305
/// One-time authenticator, 5 x 26-bit limbs (the arithmetic of poly1305-donna-32); products fit in u64.
pub fn poly1305(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    const M26: u32 = 0x03ff_ffff;
    let r0 = le32(&key[0..4]) & 0x03ff_ffff;
    let r1 = (le32(&key[3..7]) >> 2) & 0x03ff_ff03;
    let r2 = (le32(&key[6..10]) >> 4) & 0x03ff_c0ff;
    let r3 = (le32(&key[9..13]) >> 6) & 0x03f0_3fff;
    let r4 = (le32(&key[12..16]) >> 8) & 0x000f_ffff;
    let (s1, s2, s3, s4) = (r1 * 5, r2 * 5, r3 * 5, r4 * 5);
    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (0u32, 0u32, 0u32, 0u32, 0u32);

    for chunk in msg.chunks(16) {
        let mut blk = [0u8; 16];
        blk[..chunk.len()].copy_from_slice(chunk);
        if chunk.len() < 16 {
            blk[chunk.len()] = 1;
        }
        let hibit: u32 = if chunk.len() == 16 { 1 << 24 } else { 0 };
        h0 = h0.wrapping_add(le32(&blk[0..4]) & M26);
        h1 = h1.wrapping_add((le32(&blk[3..7]) >> 2) & M26);
        h2 = h2.wrapping_add((le32(&blk[6..10]) >> 4) & M26);
        h3 = h3.wrapping_add((le32(&blk[9..13]) >> 6) & M26);
        h4 = h4.wrapping_add((le32(&blk[12..16]) >> 8) | hibit);

        let (a0, a1, a2, a3, a4) = (h0 as u64, h1 as u64, h2 as u64, h3 as u64, h4 as u64);
        let (b0, b1, b2, b3, b4) = (r0 as u64, r1 as u64, r2 as u64, r3 as u64, r4 as u64);
        let (c1, c2, c3, c4) = (s1 as u64, s2 as u64, s3 as u64, s4 as u64);
        let d0 = a0 * b0 + a1 * c4 + a2 * c3 + a3 * c2 + a4 * c1;
        let mut d1 = a0 * b1 + a1 * b0 + a2 * c4 + a3 * c3 + a4 * c2;
        let mut d2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * c4 + a4 * c3;
        let mut d3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * c4;
        let mut d4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let mut c = d0 >> 26;
        h0 = (d0 as u32) & M26;
        d1 += c;
        c = d1 >> 26;
        h1 = (d1 as u32) & M26;
        d2 += c;
        c = d2 >> 26;
        h2 = (d2 as u32) & M26;
        d3 += c;
        c = d3 >> 26;
        h3 = (d3 as u32) & M26;
        d4 += c;
        c = d4 >> 26;
        h4 = (d4 as u32) & M26;
        h0 = h0.wrapping_add((c as u32).wrapping_mul(5));
        let carry = h0 >> 26;
        h0 &= M26;
        h1 = h1.wrapping_add(carry);
    }

    // full carry
    let mut c = h1 >> 26;
    h1 &= M26;
    h2 = h2.wrapping_add(c);
    c = h2 >> 26;
    h2 &= M26;
    h3 = h3.wrapping_add(c);
    c = h3 >> 26;
    h3 &= M26;
    h4 = h4.wrapping_add(c);
    c = h4 >> 26;
    h4 &= M26;
    h0 = h0.wrapping_add(c.wrapping_mul(5));
    c = h0 >> 26;
    h0 &= M26;
    h1 = h1.wrapping_add(c);

    // compute h + -p and select
    let mut g0 = h0.wrapping_add(5);
    c = g0 >> 26;
    g0 &= M26;
    let mut g1 = h1.wrapping_add(c);
    c = g1 >> 26;
    g1 &= M26;
    let mut g2 = h2.wrapping_add(c);
    c = g2 >> 26;
    g2 &= M26;
    let mut g3 = h3.wrapping_add(c);
    c = g3 >> 26;
    g3 &= M26;
    let g4 = h4.wrapping_add(c).wrapping_sub(1 << 26);
    let mask = (g4 >> 31).wrapping_sub(1); // all ones when h >= p
    let nmask = !mask;
    h0 = (h0 & nmask) | (g0 & mask);
    h1 = (h1 & nmask) | (g1 & mask);
    h2 = (h2 & nmask) | (g2 & mask);
    h3 = (h3 & nmask) | (g3 & mask);
    h4 = (h4 & nmask) | (g4 & mask);

    // h mod 2^128, then + s
    let w0 = h0 | (h1 << 26);
    let w1 = (h1 >> 6) | (h2 << 20);
    let w2 = (h2 >> 12) | (h3 << 14);
    let w3 = (h3 >> 18) | (h4 << 8);
    let mut f = w0 as u64 + le32(&key[16..20]) as u64;
    let o0 = f as u32;
    f = w1 as u64 + le32(&key[20..24]) as u64 + (f >> 32);
    let o1 = f as u32;
    f = w2 as u64 + le32(&key[24..28]) as u64 + (f >> 32);
    let o2 = f as u32;
    f = w3 as u64 + le32(&key[28..32]) as u64 + (f >> 32);
    let o3 = f as u32;
    let mut tag = [0u8; 16];
    tag[0..4].copy_from_slice(&o0.to_le_bytes());
    tag[4..8].copy_from_slice(&o1.to_le_bytes());
    tag[8..12].copy_from_slice(&o2.to_le_bytes());
    tag[12..16].copy_from_slice(&o3.to_le_bytes());
    tag
}

// ------------------------------------------------------------------------------------------------------- AEAD (RFC 8439)
fn mac_input(aad: &[u8], ct: &[u8]) -> Vec<u8> {
    let mut m = Vec::with_capacity(aad.len() + ct.len() + 32);
    m.extend_from_slice(aad);
    m.resize(m.len() + (16 - aad.len() % 16) % 16, 0);
    m.extend_from_slice(ct);
    m.resize(m.len() + (16 - ct.len() % 16) % 16, 0);
    m.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    m.extend_from_slice(&(ct.len() as u64).to_le_bytes());
    m
}

fn one_time_key(key: &[u8; 32], nonce: &[u8; 12]) -> [u8; 32] {
    let b = chacha20_block(key, 0, nonce);
    let mut k = [0u8; 32];
    k.copy_from_slice(&b[..32]);
    k
}

/// Returns (ciphertext, full 16-byte tag).
pub fn aead_encrypt(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], pt: &[u8]) -> (Vec<u8>, [u8; 16]) {
    let ct = chacha20_xor(key, 1, nonce, pt);
    let tag = poly1305(&one_time_key(key, nonce), &mac_input(aad, &ct));
    (ct, tag)
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Verifies a (possibly truncated) tag over the ciphertext; returns the plaintext on success.
pub fn aead_decrypt(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], ct: &[u8], tag: &[u8]) -> Option<Vec<u8>> {
    let full = poly1305(&one_time_key(key, nonce), &mac_input(aad, ct));
    if tag.is_empty() || tag.len() > 16 || !ct_eq(&full[..tag.len()], tag) {
        return None;
    }
    Some(chacha20_xor(key, 1, nonce, ct))
}

// ------------------------------------------------------------------------------------------------------- HKDF
/// HKDF-SHA256 (RFC 5869) with no salt, output length 32 bytes (a single expand block, which is all this protocol needs).
pub fn hkdf_sha256_32(ikm: &[u8], info: &[u8]) -> [u8; 32] {
    let prk = hmac_sha256(&[0u8; 32], ikm);
    let mut t = info.to_vec();
    t.push(1);
    hmac_sha256(&prk, &t)
}

pub fn derive_device_key(master: &[u8], dev: u16, epoch: u16) -> Result<[u8; 32], NbError> {
    if master.len() < 16 {
        return Err(NbError::Range);
    }
    let mut info = b"opc-nb/dev/".to_vec();
    info.extend_from_slice(&dev.to_be_bytes());
    if epoch > 0 {
        info.extend_from_slice(b"/e");
        info.extend_from_slice(&epoch.to_be_bytes());
    }
    Ok(hkdf_sha256_32(master, &info))
}

pub fn nonce(direction: u8, dev: u16, counter: u32, epoch: u16) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[1] = direction;
    n[2..4].copy_from_slice(&dev.to_be_bytes());
    n[4..8].copy_from_slice(&counter.to_be_bytes());
    n[8..10].copy_from_slice(&epoch.to_be_bytes());
    n
}

// ------------------------------------------------------------------------------------------------------- frames
pub fn seal(f: &Frame, key: &[u8; 32], counter: u32, direction: u8, epoch: u16, tag_len: usize) -> Result<Vec<u8>, NbError> {
    if f.payload.len() > MTU_PAYLOAD {
        return Err(NbError::Mtu);
    }
    if tag_len == 0 || tag_len > 16 {
        return Err(NbError::Range);
    }
    let hdr = header(f)?;
    let (ct, tag) = aead_encrypt(key, &nonce(direction, f.dev, counter, epoch), &hdr, &f.payload);
    let mut out = hdr;
    out.extend_from_slice(&ct);
    out.extend_from_slice(&tag[..tag_len]);
    Ok(out)
}

/// Opens a frame trying counters (last, last+window] under `epoch`. Replays, forgeries and tampered headers fail with `Auth`.
pub fn open(raw: &[u8], key: &[u8; 32], last_counter: u32, window: u32, direction: u8, epoch: u16, tag_len: usize) -> Result<(Frame, u32), NbError> {
    if tag_len == 0 || tag_len > 16 || raw.len() < 4 + tag_len {
        return Err(NbError::Short);
    }
    if raw[0] >> 6 != VER {
        return Err(NbError::Version);
    }
    let fl = raw[0] & 0x0F;
    let hl = if fl & F_FRAG != 0 { 5 } else { 4 };
    if raw.len() < hl + tag_len {
        return Err(NbError::Short);
    }
    let (hdr, rest) = raw.split_at(hl);
    let (ct, tag) = rest.split_at(rest.len() - tag_len);
    let dev = u16::from_be_bytes([raw[1], raw[2]]);
    let end = (last_counter as u64 + window as u64).min(COUNTER_MAX as u64);
    let mut c = last_counter as u64 + 1;
    while c <= end {
        if let Some(pt) = aead_decrypt(key, &nonce(direction, dev, c as u32, epoch), hdr, ct, tag) {
            let (fidx, ftot) = if fl & F_FRAG != 0 { (raw[4] >> 4, (raw[4] & 0x0F) + 1) } else { (0, 1) };
            return Ok((Frame { ftype: (raw[0] >> 4) & 3, dev, seq: raw[3], payload: pt, flags: fl & !F_FRAG, frag_idx: fidx, frag_total: ftot }, c as u32));
        }
        c += 1;
    }
    Err(NbError::Auth)
}

/// Device side: frame counter + automatic epoch rotation before the 32-bit counter can wrap.
#[derive(Debug, Clone)]
pub struct SecureSender {
    pub dev: u16,
    master: Vec<u8>,
    pub counter: u32,
    pub epoch: u16,
    pub rotate_at: u32,
    pub tag_len: usize,
    key: [u8; 32],
}

impl SecureSender {
    pub fn new(dev: u16, master: &[u8], rotate_at: u32) -> Result<Self, NbError> {
        if rotate_at == 0 {
            return Err(NbError::Range);
        }
        let key = derive_device_key(master, dev, 0)?;
        Ok(Self { dev, master: master.to_vec(), counter: 0, epoch: 0, rotate_at, tag_len: AEAD_TAG_LEN, key })
    }

    pub fn rotate(&mut self) -> Result<(), NbError> {
        if self.epoch == MAX_EPOCH {
            return Err(NbError::Range);
        }
        self.epoch += 1;
        self.counter = 0;
        self.key = derive_device_key(&self.master, self.dev, self.epoch)?;
        Ok(())
    }

    pub fn seal(&mut self, f: &Frame) -> Result<Vec<u8>, NbError> {
        if self.counter >= self.rotate_at {
            self.rotate()?;
        }
        let c = self.counter + 1; // cannot overflow: counter < rotate_at <= u32::MAX here
        let raw = seal(f, &self.key, c, UPLINK, self.epoch, self.tag_len)?;
        self.counter = c; // advance only after a frame was actually produced
        Ok(raw)
    }
}

/// Ground side: per-device (epoch, last counter); an epoch advance is accepted only after a frame authenticates under the new key.
#[derive(Debug, Clone)]
pub struct SecureReceiver {
    master: Vec<u8>,
    pub window: u32,
    pub max_epoch_skip: u16,
    pub tag_len: usize,
    state: HashMap<u16, (u16, u32)>,
    pub rejected: u64,
}

impl SecureReceiver {
    pub fn new(master: &[u8]) -> Self {
        Self { master: master.to_vec(), window: 16, max_epoch_skip: 4, tag_len: AEAD_TAG_LEN, state: HashMap::new(), rejected: 0 }
    }

    pub fn epoch_of(&self, dev: u16) -> u16 {
        self.state.get(&dev).map(|s| s.0).unwrap_or(0)
    }

    pub fn on_frame(&mut self, raw: &[u8]) -> Option<Frame> {
        if raw.len() < 4 {
            self.rejected += 1;
            return None;
        }
        let dev = u16::from_be_bytes([raw[1], raw[2]]);
        let (cur, last) = self.state.get(&dev).copied().unwrap_or((0, 0));
        let top = (cur as u32 + self.max_epoch_skip as u32).min(MAX_EPOCH as u32) as u16;
        for e in cur..=top {
            let key = match derive_device_key(&self.master, dev, e) {
                Ok(k) => k,
                Err(_) => break,
            };
            let l = if e == cur { last } else { 0 };
            if let Ok((f, c)) = open(raw, &key, l, self.window, UPLINK, e, self.tag_len) {
                let newlast = if e == cur { last.max(c) } else { c };
                self.state.insert(dev, (e, newlast));
                return Some(f);
            }
        }
        self.rejected += 1;
        None
    }
}
