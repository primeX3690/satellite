//! CCSDS Space Packet Protocol (133.0-B) codec with a CRC-16/CCITT-FALSE trailer, plus a streaming decoder.
#![forbid(unsafe_code)]

use std::fmt;

pub const HDR_LEN: usize = 6;
pub const CRC_LEN: usize = 2;
pub const APID_MAX: u16 = 2047;
pub const MAX_PAYLOAD: usize = 65536 - CRC_LEN;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Short,
    Length,
    Version,
    Crc,
    Apid,
    Size,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Error::Short => "packet too short",
            Error::Length => "length field mismatch",
            Error::Version => "bad version",
            Error::Crc => "CRC mismatch",
            Error::Apid => "APID out of range",
            Error::Size => "payload size out of range",
        };
        f.write_str(s)
    }
}

impl std::error::Error for Error {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Packet {
    pub apid: u16,
    pub seq: u16,
    pub ptype: u8,
    pub payload: Vec<u8>,
}

pub fn crc16(data: &[u8], init: u16) -> u16 {
    let mut crc = init;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };
        }
    }
    crc
}

pub fn pack(apid: u16, seq: u16, ptype: u8, payload: &[u8]) -> Result<Vec<u8>, Error> {
    if apid > APID_MAX {
        return Err(Error::Apid);
    }
    if payload.is_empty() || payload.len() > MAX_PAYLOAD {
        return Err(Error::Size);
    }
    let w1: u16 = (((ptype & 1) as u16) << 12) | (apid & 0x7FF);
    let w2: u16 = 0xC000 | (seq & 0x3FFF);
    let len_field = (payload.len() + CRC_LEN - 1) as u16;
    let mut out = Vec::with_capacity(HDR_LEN + payload.len() + CRC_LEN);
    out.extend_from_slice(&w1.to_be_bytes());
    out.extend_from_slice(&w2.to_be_bytes());
    out.extend_from_slice(&len_field.to_be_bytes());
    out.extend_from_slice(payload);
    let crc = crc16(&out, 0xFFFF);
    out.extend_from_slice(&crc.to_be_bytes());
    Ok(out)
}

pub fn unpack(raw: &[u8]) -> Result<Packet, Error> {
    if raw.len() < HDR_LEN + 1 + CRC_LEN {
        return Err(Error::Short);
    }
    let w1 = u16::from_be_bytes([raw[0], raw[1]]);
    let w2 = u16::from_be_bytes([raw[2], raw[3]]);
    let ln = u16::from_be_bytes([raw[4], raw[5]]) as usize;
    if ln + 1 + HDR_LEN != raw.len() {
        return Err(Error::Length);
    }
    if (w1 >> 13) != 0 {
        return Err(Error::Version);
    }
    let n = raw.len();
    let crc_rx = u16::from_be_bytes([raw[n - 2], raw[n - 1]]);
    if crc16(&raw[..n - CRC_LEN], 0xFFFF) != crc_rx {
        return Err(Error::Crc);
    }
    Ok(Packet { apid: w1 & 0x7FF, seq: w2 & 0x3FFF, ptype: ((w1 >> 12) & 1) as u8, payload: raw[HDR_LEN..n - CRC_LEN].to_vec() })
}

/// Streaming decoder: feed arbitrary chunks (e.g. from a ground-station modem); yields validated packets.
/// On a corrupt packet it reports the error and resynchronises by skipping the declared length.
#[derive(Default)]
pub struct StreamDecoder {
    buf: Vec<u8>,
    pub crc_errors: u64,
    pub other_errors: u64,
    pub packets: u64,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed(&mut self, chunk: &[u8]) -> Vec<Result<Packet, Error>> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        loop {
            if self.buf.len() < HDR_LEN {
                break;
            }
            let ln = u16::from_be_bytes([self.buf[4], self.buf[5]]) as usize;
            let total = HDR_LEN + ln + 1;
            if self.buf.len() < total {
                break;
            }
            let frame: Vec<u8> = self.buf.drain(..total).collect();
            match unpack(&frame) {
                Ok(p) => {
                    self.packets += 1;
                    out.push(Ok(p));
                }
                Err(e) => {
                    if e == Error::Crc {
                        self.crc_errors += 1;
                    } else {
                        self.other_errors += 1;
                    }
                    out.push(Err(e));
                }
            }
        }
        out
    }

    pub fn pending_bytes(&self) -> usize {
        self.buf.len()
    }
}
