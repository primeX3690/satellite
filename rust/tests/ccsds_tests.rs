use opc_dtn::ccsds::{crc16, pack, unpack, Error, StreamDecoder};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

// verifies: REQ-CORE-07
#[test]
fn crc_check_value() {
    assert_eq!(crc16(b"123456789", 0xFFFF), 0x29B1); // CRC-16/CCITT-FALSE
    assert_eq!(crc16(b"", 0xFFFF), 0xFFFF);
}

// verifies: REQ-CORE-07
#[test]
fn header_layout_and_roundtrip() {
    let p = pack(0x123, 77, 0, &[1, 2, 3, 4, 5]).unwrap();
    assert_eq!(&p[..6], &[0x01, 0x23, 0xC0, 77, 0x00, 6]);
    let u = unpack(&p).unwrap();
    assert_eq!((u.apid, u.seq, u.ptype, u.payload.as_slice()), (0x123, 77, 0, &[1u8, 2, 3, 4, 5][..]));
}

// verifies: REQ-CORE-07
#[test]
fn error_classification() {
    let mut p = pack(5, 1, 1, b"abcdef").unwrap();
    assert_eq!(unpack(&p[..4]), Err(Error::Short));
    assert_eq!(unpack(&p[..p.len() - 1]), Err(Error::Length));
    p[8] ^= 1;
    assert_eq!(unpack(&p), Err(Error::Crc));
    p[8] ^= 1;
    p[0] |= 0x20;
    assert_eq!(unpack(&p), Err(Error::Version));
    assert_eq!(pack(4096, 0, 0, b"x"), Err(Error::Apid));
    assert_eq!(pack(1, 0, 0, b""), Err(Error::Size));
}

// verifies: REQ-CORE-07
#[test]
fn fuzz_roundtrip_and_single_bit_detection() {
    let mut r = Lcg(42);
    for _ in 0..20000 {
        let len = (r.next() % 200 + 1) as usize;
        let pl: Vec<u8> = (0..len).map(|_| r.next() as u8).collect();
        let (apid, seq, pt) = ((r.next() & 0x7FF) as u16, (r.next() & 0x3FFF) as u16, (r.next() & 1) as u8);
        let mut p = pack(apid, seq, pt, &pl).unwrap();
        assert_eq!(unpack(&p).unwrap().payload, pl);
        let bit = (r.next() as usize) % (p.len() * 8);
        p[bit / 8] ^= 1 << (bit % 8);
        assert!(unpack(&p).is_err(), "single-bit error must never pass");
    }
}

// verifies: REQ-CORE-07
#[test]
fn garbage_never_panics() {
    let mut r = Lcg(7);
    for _ in 0..20000 {
        let n = (r.next() % 64) as usize;
        let g: Vec<u8> = (0..n).map(|_| r.next() as u8).collect();
        let _ = unpack(&g);
    }
}

// verifies: REQ-GND-03
#[test]
fn stream_decoder_handles_chunking_and_corruption() {
    let mut stream = Vec::new();
    let mut expected = 0;
    for i in 0..50u16 {
        let p = pack(0x101, i, 0, &[i as u8; 20]).unwrap();
        stream.extend_from_slice(&p);
        expected += 1;
    }
    // corrupt the payload of packet #10 (length field intact -> decoder must resync)
    let plen = 6 + 20 + 2;
    stream[10 * plen + 10] ^= 0xFF;
    let mut dec = StreamDecoder::new();
    let mut good = 0;
    for chunk in stream.chunks(13) {
        for r in dec.feed(chunk) {
            if r.is_ok() {
                good += 1;
            }
        }
    }
    assert_eq!(good, expected - 1);
    assert_eq!(dec.crc_errors, 1);
    assert_eq!(dec.pending_bytes(), 0);
}
