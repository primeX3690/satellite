//! orbital-prime Rust components: CCSDS codec, DTN bundle store, and a C ABI for cross-validation.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod aead;
pub mod ccsds;
pub mod nbstack;
pub mod sha256;
pub mod store;

use store::{AddResult, Bundle, BundleStore};

// ------------------------------------------------------------------ C ABI (used by the Python cross-validation tests)

#[no_mangle]
pub extern "C" fn opc_rs_crc16(data: *const u8, len: usize, init: u16) -> u16 {
    if data.is_null() {
        return init;
    }
    // SAFETY: caller guarantees `data` points to `len` readable bytes.
    let s = unsafe { std::slice::from_raw_parts(data, len) };
    ccsds::crc16(s, init)
}

/// Returns packet length or a negative error code (-1 apid, -2 size, -3 buffer too small, -4 null).
#[no_mangle]
pub extern "C" fn opc_rs_pack(apid: u16, seq: u16, ptype: u8, payload: *const u8, plen: usize, out: *mut u8, cap: usize) -> i64 {
    if payload.is_null() || out.is_null() {
        return -4;
    }
    // SAFETY: caller guarantees valid buffers of the stated sizes.
    let p = unsafe { std::slice::from_raw_parts(payload, plen) };
    match ccsds::pack(apid, seq, ptype, p) {
        Ok(v) if v.len() <= cap => {
            let o = unsafe { std::slice::from_raw_parts_mut(out, cap) };
            o[..v.len()].copy_from_slice(&v);
            v.len() as i64
        }
        Ok(_) => -3,
        Err(ccsds::Error::Apid) => -1,
        Err(_) => -2,
    }
}

/// 0 = ok; negative = error (-1 short, -2 length, -3 version, -4 crc, -5 null). Payload copied to `out` (cap bytes).
#[no_mangle]
pub extern "C" fn opc_rs_unpack(raw: *const u8, len: usize, apid: *mut u16, seq: *mut u16, ptype: *mut u8, out: *mut u8, cap: usize, out_len: *mut usize) -> i32 {
    if raw.is_null() || apid.is_null() || seq.is_null() || ptype.is_null() || out.is_null() || out_len.is_null() {
        return -5;
    }
    let r = unsafe { std::slice::from_raw_parts(raw, len) };
    match ccsds::unpack(r) {
        Ok(p) => {
            if p.payload.len() > cap {
                return -5;
            }
            unsafe {
                *apid = p.apid;
                *seq = p.seq;
                *ptype = p.ptype;
                *out_len = p.payload.len();
                std::slice::from_raw_parts_mut(out, cap)[..p.payload.len()].copy_from_slice(&p.payload);
            }
            0
        }
        Err(ccsds::Error::Short) => -1,
        Err(ccsds::Error::Length) => -2,
        Err(ccsds::Error::Version) => -3,
        Err(ccsds::Error::Crc) => -4,
        Err(_) => -5,
    }
}

#[no_mangle]
pub extern "C" fn opc_store_new(capacity_bytes: u64, seen_capacity: u64) -> *mut BundleStore {
    Box::into_raw(Box::new(BundleStore::new(capacity_bytes, seen_capacity as usize)))
}

/// # Safety
/// `s` must come from `opc_store_new` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn opc_store_free(s: *mut BundleStore) {
    if !s.is_null() {
        drop(unsafe { Box::from_raw(s) });
    }
}

/// 1 added, 0 duplicate, -1 rejected (overflow / oversize / non-finite), -9 null handle.
///
/// # Safety
/// `s` must be a valid handle.
#[no_mangle]
pub unsafe extern "C" fn opc_store_add(s: *mut BundleStore, prio: u8, t_gen: f64, dev: u32, mid: u32, size: u32, ttl_s: f64) -> i32 {
    let Some(st) = (unsafe { s.as_mut() }) else { return -9 };
    match st.add(Bundle { prio, t_gen, dev, mid, size, ttl_s }) {
        AddResult::Added => 1,
        AddResult::Duplicate => 0,
        AddResult::Rejected => -1,
    }
}

/// # Safety
/// `s` must be a valid handle.
#[no_mangle]
pub unsafe extern "C" fn opc_store_purge(s: *mut BundleStore, t: f64) -> u64 {
    match unsafe { s.as_mut() } {
        Some(st) => st.purge(t),
        None => 0,
    }
}

/// Pops up to `nbytes` of bundles; writes (dev, mid) pairs to the output arrays (at most `cap`) and returns the count.
///
/// # Safety
/// `s` valid handle; `out_dev`/`out_mid` must have room for `cap` u32 values.
#[no_mangle]
pub unsafe extern "C" fn opc_store_pop(s: *mut BundleStore, nbytes: u64, out_dev: *mut u32, out_mid: *mut u32, cap: usize) -> usize {
    let Some(st) = (unsafe { s.as_mut() }) else { return 0 };
    let v = st.pop_up_to(nbytes);
    let n = v.len().min(cap);
    for (i, b) in v.iter().take(n).enumerate() {
        unsafe {
            *out_dev.add(i) = b.dev;
            *out_mid.add(i) = b.mid;
        }
    }
    n
}

/// Writes [len, used, dropped_overflow, dropped_ttl, duplicates] into `out5`.
///
/// # Safety
/// `s` valid handle; `out5` points to 5 u64 values.
#[no_mangle]
pub unsafe extern "C" fn opc_store_stats(s: *mut BundleStore, out5: *mut u64) {
    if let Some(st) = unsafe { s.as_ref() } {
        let v = [st.len() as u64, st.used(), st.dropped_overflow, st.dropped_ttl, st.duplicates];
        for (i, x) in v.iter().enumerate() {
            unsafe { *out5.add(i) = *x };
        }
    }
}

/// # Safety
/// `s` valid handle.
#[no_mangle]
pub unsafe extern "C" fn opc_store_lose_all(s: *mut BundleStore) -> u64 {
    match unsafe { s.as_mut() } {
        Some(st) => st.lose_all(),
        None => 0,
    }
}


// ------------------------------------------------------------------ C ABI: HMAC, NB-IoT frames, varints

#[no_mangle]
pub extern "C" fn opc_rs_hmac_sha256(key: *const u8, klen: usize, msg: *const u8, mlen: usize, out32: *mut u8) -> i32 {
    if key.is_null() || msg.is_null() || out32.is_null() {
        return -1;
    }
    // SAFETY: caller guarantees the buffers are valid for the stated lengths (out32: 32 bytes).
    let (k, m) = unsafe { (std::slice::from_raw_parts(key, klen), std::slice::from_raw_parts(msg, mlen)) };
    let d = sha256::hmac_sha256(k, m);
    unsafe { std::slice::from_raw_parts_mut(out32, 32).copy_from_slice(&d) };
    0
}

/// Encodes one NB-IoT frame; returns its length or a negative error (-1 range, -2 MTU, -3 buffer small, -4 null).
#[no_mangle]
pub extern "C" fn opc_nb_encode(ftype: u8, dev: u16, seq: u8, flags: u8, frag_idx: u8, frag_total: u8, payload: *const u8, plen: usize,
                                key: *const u8, klen: usize, counter: u32, out: *mut u8, cap: usize) -> i64 {
    if (payload.is_null() && plen > 0) || key.is_null() || out.is_null() {
        return -4;
    }
    let p = if plen == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(payload, plen) } };
    let k = unsafe { std::slice::from_raw_parts(key, klen) };
    let f = nbstack::Frame { ftype, dev, seq, payload: p.to_vec(), flags, frag_idx, frag_total };
    match nbstack::encode(&f, k, counter) {
        Ok(v) if v.len() <= cap => {
            unsafe { std::slice::from_raw_parts_mut(out, cap)[..v.len()].copy_from_slice(&v) };
            v.len() as i64
        }
        Ok(_) => -3,
        Err(nbstack::NbError::Mtu) => -2,
        Err(_) => -1,
    }
}

/// Decodes a frame; fields written through the out pointers (`out_fields`: ftype, flags, seq, frag_idx, frag_total as 5 bytes).
/// Returns 0 ok, -1 short, -2 version, -3 auth, -4 null/buffer.
#[no_mangle]
pub extern "C" fn opc_nb_decode(raw: *const u8, len: usize, key: *const u8, klen: usize, last_counter: u32, window: u32, out_dev: *mut u16,
                                out_fields: *mut u8, out_payload: *mut u8, cap: usize, out_plen: *mut usize, out_counter: *mut u32) -> i32 {
    if raw.is_null() || key.is_null() || out_dev.is_null() || out_fields.is_null() || out_payload.is_null() || out_plen.is_null() || out_counter.is_null() {
        return -4;
    }
    let (r, k) = unsafe { (std::slice::from_raw_parts(raw, len), std::slice::from_raw_parts(key, klen)) };
    match nbstack::decode(r, k, last_counter, window) {
        Ok((f, c)) => {
            if f.payload.len() > cap {
                return -4;
            }
            unsafe {
                *out_dev = f.dev;
                *out_counter = c;
                *out_plen = f.payload.len();
                let of = std::slice::from_raw_parts_mut(out_fields, 5);
                of.copy_from_slice(&[f.ftype, f.flags, f.seq, f.frag_idx, f.frag_total]);
                std::slice::from_raw_parts_mut(out_payload, cap)[..f.payload.len()].copy_from_slice(&f.payload);
            }
            0
        }
        Err(nbstack::NbError::Short) => -1,
        Err(nbstack::NbError::Version) => -2,
        Err(_) => -3,
    }
}

/// Varint encode (value is raw u64; use zigzag first for signed). Returns bytes written or -1 if `cap` is too small.
#[no_mangle]
pub extern "C" fn opc_varint_encode(value: u64, out: *mut u8, cap: usize) -> i32 {
    if out.is_null() {
        return -1;
    }
    let mut v = Vec::new();
    nbstack::put_varint(&mut v, value);
    if v.len() > cap {
        return -1;
    }
    unsafe { std::slice::from_raw_parts_mut(out, cap)[..v.len()].copy_from_slice(&v) };
    v.len() as i32
}

/// Returns bytes consumed (> 0) or -1 for truncated/oversized input.
#[no_mangle]
pub extern "C" fn opc_varint_decode(buf: *const u8, len: usize, out_value: *mut u64) -> i32 {
    if buf.is_null() || out_value.is_null() {
        return -1;
    }
    let b = unsafe { std::slice::from_raw_parts(buf, len) };
    match nbstack::get_varint(b, 0) {
        Some((u, n)) => {
            unsafe { *out_value = u };
            n as i32
        }
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn opc_zigzag(n: i64) -> u64 {
    nbstack::zigzag(n)
}
