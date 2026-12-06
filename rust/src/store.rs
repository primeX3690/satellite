//! Delay-tolerant bundle store: priority service, TTL purge, bounded dedupe window and an
//! evict-lowest-priority-newest overflow policy. Semantics are identical to the Python reference
//! (`sat_iot/protocol.py::BundleStore`) and verified against it by randomised cross-validation.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashSet, VecDeque};

#[derive(Debug, Clone, PartialEq)]
pub struct Bundle {
    pub prio: u8,
    pub t_gen: f64,
    pub dev: u32,
    pub mid: u32,
    pub size: u32,
    pub ttl_s: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddResult {
    Added,
    Duplicate,
    Rejected,
}

/// Order-preserving map of an f64 onto u64 (total order for finite values).
fn ord_key(x: f64) -> u64 {
    let b = x.to_bits();
    if b >> 63 == 1 { !b } else { b | (1u64 << 63) }
}

type Key = (u8, u64, u64); // (priority, generation time, arrival sequence)

pub struct BundleStore {
    capacity: u64,
    seen_capacity: usize,
    used: u64,
    seq: u64,
    items: BTreeMap<Key, Bundle>,
    seen: HashSet<(u32, u32)>,
    seen_order: VecDeque<(u32, u32)>,
    pub dropped_overflow: u64,
    pub dropped_ttl: u64,
    pub duplicates: u64,
}

impl BundleStore {
    pub fn new(capacity_bytes: u64, seen_capacity: usize) -> Self {
        Self {
            capacity: capacity_bytes,
            seen_capacity,
            used: 0,
            seq: 0,
            items: BTreeMap::new(),
            seen: HashSet::new(),
            seen_order: VecDeque::new(),
            dropped_overflow: 0,
            dropped_ttl: 0,
            duplicates: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn used(&self) -> u64 {
        self.used
    }

    pub fn add(&mut self, b: Bundle) -> AddResult {
        if !b.t_gen.is_finite() {
            self.dropped_overflow += 1;
            return AddResult::Rejected;
        }
        let id = (b.dev, b.mid);
        if self.seen.contains(&id) {
            self.duplicates += 1;
            return AddResult::Duplicate;
        }
        if u64::from(b.size) > self.capacity {
            self.dropped_overflow += 1;
            return AddResult::Rejected;
        }
        self.seq += 1;
        let key: Key = (b.prio, ord_key(b.t_gen), self.seq);
        while self.used + u64::from(b.size) > self.capacity {
            let worst = match self.items.keys().next_back().copied() {
                Some(k) => k,
                None => break,
            };
            if worst <= key {
                self.dropped_overflow += 1;
                return AddResult::Rejected;
            }
            if let Some(w) = self.items.remove(&worst) {
                self.used -= u64::from(w.size);
            }
            self.dropped_overflow += 1;
        }
        self.seen.insert(id);
        self.seen_order.push_back(id);
        while self.seen_order.len() > self.seen_capacity {
            if let Some(old) = self.seen_order.pop_front() {
                self.seen.remove(&old);
            }
        }
        self.used += u64::from(b.size);
        self.items.insert(key, b);
        AddResult::Added
    }

    pub fn purge(&mut self, t: f64) -> u64 {
        let expired: Vec<Key> = self.items.iter().filter(|(_, b)| t - b.t_gen > b.ttl_s).map(|(k, _)| *k).collect();
        for k in &expired {
            if let Some(b) = self.items.remove(k) {
                self.used -= u64::from(b.size);
            }
        }
        self.dropped_ttl += expired.len() as u64;
        expired.len() as u64
    }

    /// Pop bundles in service order while they fit in `nbytes` (stops at the first that does not).
    pub fn pop_up_to(&mut self, nbytes: u64) -> Vec<Bundle> {
        let mut out = Vec::new();
        let mut total = 0u64;
        while let Some((&k, b)) = self.items.iter().next() {
            if total + u64::from(b.size) > nbytes {
                break;
            }
            total += u64::from(b.size);
            self.used -= u64::from(b.size);
            let _ = b;
            if let Some(b) = self.items.remove(&k) {
                out.push(b);
            }
        }
        out
    }

    pub fn lose_all(&mut self) -> u64 {
        let n = self.items.len() as u64;
        self.items.clear();
        self.used = 0;
        n
    }
}
