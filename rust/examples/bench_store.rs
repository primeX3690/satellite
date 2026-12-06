//! Throughput of the DTN bundle store and CCSDS codec (native, no FFI overhead).
//! Same deterministic workload as benchmarks/native_bench.py. Prints JSON.
use opc_dtn::ccsds;
use opc_dtn::store::{Bundle, BundleStore};
use std::time::Instant;

fn main() {
    let n: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(200_000);
    let mut s = BundleStore::new(400_000, 200_000);
    let t0 = Instant::now();
    let mut popped = 0usize;
    for i in 0..n {
        s.add(Bundle { prio: (i % 3) as u8, t_gen: i as f64 * 0.1, dev: i % 1000, mid: i, size: 40, ttl_s: 1e9 });
        if i % 50 == 49 {
            popped += s.pop_up_to(2000).len();
        }
    }
    let store_s = t0.elapsed().as_secs_f64();
    let payload = [0xA5u8; 64];
    let m = 200_000u32;
    let t1 = Instant::now();
    let mut acc = 0u64;
    for i in 0..m {
        let p = ccsds::pack(0x101, (i & 0x3FFF) as u16, 0, &payload).unwrap();
        acc += ccsds::unpack(&p).unwrap().payload.len() as u64;
    }
    let codec_s = t1.elapsed().as_secs_f64();
    println!("{{\"store_ops\":{},\"store_s\":{:.6},\"popped\":{},\"codec_roundtrips\":{},\"codec_s\":{:.6},\"check\":{}}}", n, store_s, popped, m, codec_s, acc);
}
