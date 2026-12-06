use opc_dtn::nbstack::{decode, encode, get_varint, put_varint, unzigzag, zigzag, Frame, NbError};
use opc_dtn::sha256::{hmac_sha256, sha256};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

// verifies: REQ-NB-02
#[test]
fn sha256_nist_vectors() {
    assert_eq!(hex(&sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

// verifies: REQ-NB-02
#[test]
fn hmac_rfc4231_vectors() {
    assert_eq!(hex(&hmac_sha256(&[0x0b; 20], b"Hi There")), "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");
    assert_eq!(hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")), "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    assert_eq!(hex(&hmac_sha256(&[0xaa; 131], b"Test Using Larger Than Block-Size Key - Hash Key First")), "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
}

// verifies: REQ-NB-01
#[test]
fn frame_roundtrip_tamper_and_replay() {
    let key = b"0123456789abcdef";
    let f = Frame { ftype: 0, dev: 0x1234, seq: 7, payload: b"hello".to_vec(), flags: 2, frag_idx: 2, frag_total: 5 };
    let raw = encode(&f, key, 41).unwrap();
    assert_eq!(raw.len(), 5 + 5 + 4);
    let (g, c) = decode(&raw, key, 40, 16).unwrap();
    assert_eq!((g.dev, g.seq, g.frag_idx, g.frag_total, g.payload.as_slice(), c), (0x1234, 7, 2, 5, &b"hello"[..], 41));
    assert_eq!(decode(&raw, key, 41, 16), Err(NbError::Auth));               // replay (counter not newer)
    assert_eq!(decode(&raw, key, 20, 16), Err(NbError::Auth));               // outside the window
    let mut bad = raw.clone();
    bad[6] ^= 1;
    assert_eq!(decode(&bad, key, 40, 16), Err(NbError::Auth));
    assert_eq!(decode(&raw, b"wrong-key-wrong!", 40, 16), Err(NbError::Auth));
    assert_eq!(decode(&raw[..5], key, 40, 16), Err(NbError::Short));
    assert!(encode(&Frame { payload: vec![0; 41], ..f.clone() }, key, 1).is_err());
}

// verifies: REQ-NB-01
#[test]
fn fuzz_frames_and_garbage() {
    let key = b"fuzz-key-0123456";
    let mut r = Lcg(5);
    for _ in 0..5000 {
        let n = (r.next() % 41) as usize;
        let payload: Vec<u8> = (0..n).map(|_| r.next() as u8).collect();
        let tot = (r.next() % 16 + 1) as u8;
        let f = Frame { ftype: (r.next() % 4) as u8, dev: r.next() as u16, seq: r.next() as u8, payload, flags: (r.next() % 14) as u8 & !1, frag_idx: (r.next() % tot as u32) as u8, frag_total: tot };
        let c = r.next() % 100_000 + 1;
        let raw = encode(&f, key, c).unwrap();
        let (g, cc) = decode(&raw, key, c - 1, 4).unwrap();
        assert_eq!((g.ftype, g.dev, g.seq, g.payload, cc), (f.ftype, f.dev, f.seq, f.payload.clone(), c));
        let mut bad = raw.clone();
        let bit = (r.next() as usize) % (bad.len() * 8);
        bad[bit / 8] ^= 1 << (bit % 8);
        assert!(decode(&bad, key, c - 1, 4).is_err());
        let junk: Vec<u8> = (0..(r.next() % 30) as usize).map(|_| r.next() as u8).collect();
        let _ = decode(&junk, key, 0, 8);
    }
}

// verifies: REQ-TLM-04
#[test]
fn varint_zigzag_roundtrip() {
    let mut r = Lcg(9);
    for _ in 0..20000 {
        let n = ((r.next() as i64) << 20) ^ (r.next() as i64) - (1 << 40);
        assert_eq!(unzigzag(zigzag(n)), n);
        let u = ((r.next() as u64) << 32 | r.next() as u64) >> (r.next() % 60);
        let mut b = Vec::new();
        put_varint(&mut b, u);
        assert_eq!(get_varint(&b, 0), Some((u, b.len())));
    }
    assert_eq!(get_varint(&[0x80, 0x80], 0), None);
    assert_eq!(get_varint(&[0xff; 12], 0), None);
}
