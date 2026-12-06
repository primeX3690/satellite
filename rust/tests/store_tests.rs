use opc_dtn::store::{AddResult, Bundle, BundleStore};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn b(prio: u8, t: f64, dev: u32, mid: u32, size: u32) -> Bundle {
    Bundle { prio, t_gen: t, dev, mid, size, ttl_s: 1e9 }
}

// verifies: REQ-IOT-01
#[test]
fn alerts_served_first_and_overflow_keeps_alerts() {
    let mut s = BundleStore::new(200, 1000);
    for i in 0..10u32 {
        s.add(b(1, i as f64, 1, i, 40));
    }
    assert!(s.used() <= 200);
    assert_eq!(s.add(b(0, 99.0, 2, 0, 40)), AddResult::Added);
    let out = s.pop_up_to(40);
    assert_eq!(out[0].prio, 0);
}

// verifies: REQ-IOT-02
#[test]
fn dedupe_ttl_oversize() {
    let mut s = BundleStore::new(1000, 1000);
    let mut x = b(1, 0.0, 1, 1, 30);
    x.ttl_s = 100.0;
    assert_eq!(s.add(x.clone()), AddResult::Added);
    assert_eq!(s.add(x), AddResult::Duplicate);
    assert_eq!(s.purge(500.0), 1);
    assert!(s.is_empty() && s.used() == 0 && s.dropped_ttl == 1);
    assert_eq!(s.add(b(1, 0.0, 9, 9, 5000)), AddResult::Rejected); // can never fit
    assert!(s.used() <= 1000);
}

// verifies: REQ-IOT-02
#[test]
fn bounded_dedupe_window_forgets_oldest() {
    let mut s = BundleStore::new(1_000_000, 3);
    for i in 0..5u32 {
        s.add(b(1, i as f64, 1, i, 10));
    }
    s.pop_up_to(1_000_000);
    assert_eq!(s.add(b(1, 10.0, 1, 4, 10)), AddResult::Duplicate); // still remembered
    assert_eq!(s.add(b(1, 11.0, 1, 0, 10)), AddResult::Added); // forgotten
}

/// Naive O(n) reference with the specified semantics; the optimised store must match it exactly.
struct Naive {
    cap: u64,
    seen_cap: usize,
    used: u64,
    seq: u64,
    items: Vec<((u8, f64, u64), Bundle)>,
    seen: Vec<(u32, u32)>,
    dropped: u64,
    dups: u64,
}
impl Naive {
    fn key_lt(a: &(u8, f64, u64), b: &(u8, f64, u64)) -> bool {
        (a.0, a.1, a.2) < (b.0, b.1, b.2)
    }
    fn add(&mut self, x: Bundle) -> AddResult {
        if self.seen.contains(&(x.dev, x.mid)) {
            self.dups += 1;
            return AddResult::Duplicate;
        }
        if x.size as u64 > self.cap {
            self.dropped += 1;
            return AddResult::Rejected;
        }
        self.seq += 1;
        let key = (x.prio, x.t_gen, self.seq);
        while self.used + x.size as u64 > self.cap {
            if self.items.is_empty() {
                break;
            }
            let wi = (0..self.items.len()).fold(0, |m, i| if Self::key_lt(&self.items[m].0, &self.items[i].0) { i } else { m });
            if !Self::key_lt(&key, &self.items[wi].0) {
                self.dropped += 1;
                return AddResult::Rejected;
            }
            self.used -= self.items[wi].1.size as u64;
            self.items.remove(wi);
            self.dropped += 1;
        }
        self.seen.push((x.dev, x.mid));
        while self.seen.len() > self.seen_cap {
            self.seen.remove(0);
        }
        self.used += x.size as u64;
        self.items.push((key, x));
        AddResult::Added
    }
    fn pop(&mut self, nbytes: u64) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        let mut total = 0;
        loop {
            if self.items.is_empty() {
                break;
            }
            let mi = (0..self.items.len()).fold(0, |m, i| if Self::key_lt(&self.items[i].0, &self.items[m].0) { i } else { m });
            let sz = self.items[mi].1.size as u64;
            if total + sz > nbytes {
                break;
            }
            total += sz;
            self.used -= sz;
            let (_, bd) = self.items.remove(mi);
            out.push((bd.dev, bd.mid));
        }
        out
    }
    fn purge(&mut self, t: f64) {
        let before = self.items.len();
        self.items.retain(|(_, x)| !(t - x.t_gen > x.ttl_s));
        let _ = before;
        self.used = self.items.iter().map(|(_, x)| x.size as u64).sum();
    }
}

// verifies: REQ-IOT-01, REQ-IOT-02
#[test]
fn model_based_random_operations_match_naive_reference() {
    for seed in 0..20u64 {
        let mut r = Lcg(seed * 7919 + 1);
        let cap = (r.next() % 600 + 100) as u64;
        let seen_cap = (r.next() % 40 + 3) as usize;
        let mut fast = BundleStore::new(cap, seen_cap);
        let mut slow = Naive { cap, seen_cap, used: 0, seq: 0, items: vec![], seen: vec![], dropped: 0, dups: 0 };
        let mut t = 0.0f64;
        for _ in 0..3000 {
            match r.next() % 10 {
                0..=6 => {
                    t += (r.next() % 5) as f64 * 0.5;
                    let x = Bundle { prio: (r.next() % 3) as u8, t_gen: t - (r.next() % 4) as f64, dev: r.next() % 30, mid: r.next() % 60, size: r.next() % 120 + 1, ttl_s: 20.0 + (r.next() % 60) as f64 };
                    assert_eq!(fast.add(x.clone()), slow.add(x));
                }
                7 | 8 => {
                    let n = (r.next() % 400) as u64;
                    let a: Vec<(u32, u32)> = fast.pop_up_to(n).iter().map(|x| (x.dev, x.mid)).collect();
                    assert_eq!(a, slow.pop(n));
                }
                _ => {
                    fast.purge(t);
                    slow.purge(t);
                }
            }
            assert_eq!(fast.used(), slow.used);
            assert!(fast.used() <= cap);
            assert_eq!(fast.len(), slow.items.len());
        }
        assert_eq!((fast.dropped_overflow, fast.duplicates), (slow.dropped, slow.dups));
    }
}
