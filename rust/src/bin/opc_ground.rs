//! opc-ground: ground-segment decoder for orbital-prime CCSDS telemetry files.
//!
//! usage: opc-ground <file.bin> [--json] [--records]
//! Exit status: 0 = all packets valid, 2 = CRC/format errors found, 1 = usage / I/O error.

use opc_dtn::ccsds::{Error, StreamDecoder};
use std::collections::BTreeMap;
use std::io::Read;

const APID_IOT: u16 = 0x101;
const APID_SAR: u16 = 0x201;

fn decode_iot(payload: &[u8]) -> Vec<(u32, u32, u16, u16)> {
    let mut v = Vec::new();
    let mut i = 0;
    while i + 12 <= payload.len() {
        let dev = u32::from_be_bytes([payload[i], payload[i + 1], payload[i + 2], payload[i + 3]]);
        let mid = u32::from_be_bytes([payload[i + 4], payload[i + 5], payload[i + 6], payload[i + 7]]);
        let prio = u16::from_be_bytes([payload[i + 8], payload[i + 9]]);
        let size = u16::from_be_bytes([payload[i + 10], payload[i + 11]]);
        v.push((dev, mid, prio, size));
        i += 12 + (size as usize).min(4);
    }
    v
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let json = args.iter().any(|a| a == "--json");
    let records = args.iter().any(|a| a == "--records");
    let Some(path) = args.iter().find(|a| !a.starts_with("--")) else {
        eprintln!("usage: opc-ground <file.bin> [--json] [--records]");
        std::process::exit(1);
    };
    let mut data = Vec::new();
    if let Err(e) = std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut data)) {
        eprintln!("cannot read {path}: {e}");
        std::process::exit(1);
    }
    let mut dec = StreamDecoder::new();
    let mut per_apid: BTreeMap<u16, (u64, u64)> = BTreeMap::new(); // apid -> (packets, payload bytes)
    let mut lines = Vec::new();
    let mut iot_records = 0u64;
    let mut seq_gaps = 0u64;
    let mut last_seq: BTreeMap<u16, u16> = BTreeMap::new();
    for chunk in data.chunks(997) {
        for r in dec.feed(chunk) {
            match r {
                Ok(p) => {
                    let e = per_apid.entry(p.apid).or_insert((0, 0));
                    e.0 += 1;
                    e.1 += p.payload.len() as u64;
                    if let Some(prev) = last_seq.insert(p.apid, p.seq) {
                        if p.seq != (prev + 1) & 0x3FFF {
                            seq_gaps += 1;
                        }
                    }
                    if p.apid == APID_IOT {
                        let recs = decode_iot(&p.payload);
                        iot_records += recs.len() as u64;
                        if records {
                            for (dev, mid, prio, size) in recs {
                                lines.push(format!("  iot dev={dev} mid={mid} prio={prio} size={size}"));
                            }
                        }
                    }
                    if !json {
                        let kind = match p.apid { APID_IOT => "iot", APID_SAR => "sar", _ => "other" };
                        lines.push(format!("apid=0x{:03X} seq={} len={} type={} ok", p.apid, p.seq, p.payload.len(), kind));
                    }
                }
                Err(Error::Crc) => lines.push("packet: CRC error".to_string()),
                Err(e) => lines.push(format!("packet: {e}")),
            }
        }
    }
    let errors = dec.crc_errors + dec.other_errors;
    if json {
        let apids: Vec<String> = per_apid
            .iter()
            .map(|(a, (n, b))| format!("{{\"apid\":{a},\"packets\":{n},\"payload_bytes\":{b}}}"))
            .collect();
        println!(
            "{{\"packets\":{},\"crc_errors\":{},\"other_errors\":{},\"sequence_gaps\":{},\"iot_records\":{},\"trailing_bytes\":{},\"apids\":[{}]}}",
            dec.packets, dec.crc_errors, dec.other_errors, seq_gaps, iot_records, dec.pending_bytes(), apids.join(",")
        );
    } else {
        for l in &lines {
            println!("{l}");
        }
        println!("summary: {} packets, {} CRC errors, {} other errors, {} sequence gaps, {} IoT records, {} trailing bytes",
                 dec.packets, dec.crc_errors, dec.other_errors, seq_gaps, iot_records, dec.pending_bytes());
    }
    std::process::exit(if errors > 0 { 2 } else { 0 });
}
