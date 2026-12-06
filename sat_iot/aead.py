"""Confidential + authenticated NB-IoT frames (ChaCha20-Poly1305, RFC 8439) with per-device key derivation and epoch rekeying.

Closes the gap noted in docs/ROADMAP.md ("integrity only, no payload encryption").

Design
  * key hierarchy : master key (ground only) --HKDF-SHA256(info="opc-nb/dev/<id>")--> 32 B device key.  A captured sensor
                    exposes only its own key.
  * nonce (12 B)  : 0x00 | direction(1) | dev(2) | counter(4) | epoch(2) | 0x00 0x00  -> never reused while (epoch, counter) is
                    monotonic.  The counter and epoch are NOT transmitted (saves 6 B): the receiver searches by trial decryption.
  * AAD           : the cleartext frame header (type/flags/dev/seq[/frag]) - header tampering fails authentication.
  * tag           : 8 B (truncated Poly1305, a deliberate airtime trade; forgery probability per attempt 2^-64).  tag_len=16 available.
  * rekeying      : epoch e >= 0 selects the key  HKDF(master, info="opc-nb/dev/<id>" [+ "/e" + e(2 B BE) for e > 0]).  Epoch 0 is
                    bit-identical to the pre-rotation format.  The sender rotates automatically before the 32-bit counter can wrap
                    (`rotate_at`) or on demand (`rotate()`).  The receiver tries (epoch, counter window) first and then
                    epoch+1..+max_skip with counters restarting at 1.  An epoch advance is accepted only after a frame authenticates
                    under the new key, and frames from older epochs are rejected afterwards (strict, like the counter rule).
Overhead for a ship fix: 4 B header + 8 B tag = 12 B + payload (HMAC stack: 8 B), i.e. +4 B buys confidentiality.
"""
from __future__ import annotations
import hmac
from dataclasses import dataclass, field
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from .stack import Frame, FrameError, _header, VER, F_FRAG, F_ACKREQ, F_ALERT, MTU_PAYLOAD, fragment

TAG_LEN = 8
UPLINK, DOWNLINK = 0, 1
MAX_EPOCH = 0xFFFF
COUNTER_MAX = 2 ** 32 - 1


def derive_device_key(master: bytes, dev: int, epoch: int = 0) -> bytes:
    if len(master) < 16:
        raise FrameError("master key too short")
    if not 0 <= epoch <= MAX_EPOCH:
        raise FrameError("key epochs exhausted: re-provision the device")
    info = b"opc-nb/dev/" + dev.to_bytes(2, "big") + (b"/e" + epoch.to_bytes(2, "big") if epoch else b"")
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(master)


def _nonce(direction: int, dev: int, counter: int, epoch: int = 0) -> bytes:
    if not 0 <= counter <= COUNTER_MAX:
        raise FrameError("frame counter exhausted: rekey required")
    return b"\x00" + bytes([direction]) + dev.to_bytes(2, "big") + counter.to_bytes(4, "big") + epoch.to_bytes(2, "big") + b"\x00\x00"


def seal(f: Frame, key: bytes, counter: int, direction: int = UPLINK, tag_len: int = TAG_LEN, epoch: int = 0) -> bytes:
    if len(f.payload) > MTU_PAYLOAD:
        raise FrameError("payload exceeds MTU; fragment first")
    hdr = _header(f)
    n = len(f.payload)
    ct = ChaCha20Poly1305(key).encrypt(_nonce(direction, f.dev, counter, epoch), f.payload, hdr)   # ciphertext || 16 B tag
    return hdr + ct[:n] + ct[n:n + tag_len]


def _xor_keystream(key: bytes, nonce: bytes, data: bytes) -> bytes:
    """ChaCha20 keystream (block counter starts at 1, as in the AEAD construction) XOR data."""
    full = (1).to_bytes(4, "little") + nonce
    return Cipher(algorithms.ChaCha20(key, full), mode=None).encryptor().update(data)


def open_(raw: bytes, key: bytes, last_counter: int, window: int = 16, direction: int = UPLINK, tag_len: int = TAG_LEN, epoch: int = 0):
    """Returns (Frame, counter) or raises FrameError.  Truncated tags are verified by re-computing the full tag with the
    candidate counter and comparing the prefix in constant time."""
    if len(raw) < 4 + tag_len:
        raise FrameError("short frame")
    b0 = raw[0]
    if (b0 >> 6) != VER:
        raise FrameError("bad version")
    fl = b0 & 0x0F
    hl = 5 if fl & F_FRAG else 4
    if len(raw) < hl + tag_len:
        raise FrameError("short frame")
    hdr, ct, tag = raw[:hl], raw[hl:-tag_len], raw[-tag_len:]
    dev = int.from_bytes(raw[1:3], "big")
    aead = ChaCha20Poly1305(key)
    for c in range(last_counter + 1, min(last_counter + 1 + window, COUNTER_MAX + 1)):
        nonce = _nonce(direction, dev, c, epoch)
        pt = _xor_keystream(key, nonce, ct)
        full = aead.encrypt(nonce, pt, hdr)
        if hmac.compare_digest(full[len(ct):len(ct) + tag_len], tag):
            fidx, ftot = (raw[4] >> 4, (raw[4] & 0x0F) + 1) if fl & F_FRAG else (0, 1)
            return Frame((b0 >> 4) & 3, dev, raw[3], pt, fl & ~F_FRAG, fidx, ftot), c
    raise FrameError("authentication failed or replayed/out-of-window counter")


@dataclass
class SecureSender:
    dev: int
    master: bytes
    counter: int = 0
    seq: int = 0
    tag_len: int = TAG_LEN
    epoch: int = 0
    rotate_at: int = COUNTER_MAX            # rotate after this many frames under one key (lower it to rotate sooner)
    rotations: int = 0
    _key: bytes = field(init=False, repr=False)

    def __post_init__(self):
        if not 1 <= self.rotate_at <= COUNTER_MAX:
            raise FrameError("rotate_at must be in [1, 2^32-1]")
        self._key = derive_device_key(self.master, self.dev, self.epoch)

    def rotate(self):
        """Move to the next key epoch; the counter restarts (the nonce changes with the epoch, so no nonce is ever reused)."""
        if self.epoch >= MAX_EPOCH:
            raise FrameError("key epochs exhausted: re-provision the device")
        self.epoch += 1; self.counter = 0; self.rotations += 1
        self._key = derive_device_key(self.master, self.dev, self.epoch)

    def send(self, payload: bytes, alert: bool = False) -> list[bytes]:
        seq = self.seq; self.seq = (self.seq + 1) & 0xFF
        out = []
        for fr in fragment(payload, self.dev, seq, F_ALERT if alert else 0):
            if self.counter >= self.rotate_at:
                self.rotate()
            self.counter += 1
            out.append(seal(fr, self._key, self.counter, UPLINK, self.tag_len, self.epoch))
        return out


@dataclass
class SecureReceiver:
    """Ground side: holds only the master key; derives each device's key per epoch on demand."""
    master: bytes
    window: int = 16
    tag_len: int = TAG_LEN
    max_epoch_skip: int = 4                 # consecutive rotations whose frames may all be lost before an out-of-band resync is needed
    _keys: dict = field(default_factory=dict)
    _last: dict = field(default_factory=dict)
    _epoch: dict = field(default_factory=dict)
    _asm: dict = field(default_factory=dict)
    delivered: set = field(default_factory=set)
    rejected: int = 0
    epoch_advances: int = 0

    def _key(self, dev, epoch):
        k = (dev, epoch)
        if k not in self._keys:
            if len(self._keys) > 4096:
                self._keys.clear()
            self._keys[k] = derive_device_key(self.master, dev, epoch)
        return self._keys[k]

    def on_frame(self, raw: bytes):
        if len(raw) < 4:
            self.rejected += 1
            return None
        dev = int.from_bytes(raw[1:3], "big")
        cur = self._epoch.get(dev, 0); last = self._last.get(dev, 0)
        hit = None
        for e in range(cur, min(cur + 1 + self.max_epoch_skip, MAX_EPOCH + 1)):
            try:
                f, c = open_(raw, self._key(dev, e), last if e == cur else 0, self.window, UPLINK, self.tag_len, e)
                hit = (f, c, e); break
            except FrameError:
                continue
        if hit is None:
            self.rejected += 1
            return None
        f, c, e = hit
        if e > cur:
            self._epoch[dev] = e; self._last[dev] = c; self.epoch_advances += 1
        else:
            self._last[dev] = max(last, c)
        k = (f.dev, f.seq)
        if k in self.delivered:
            return (1 << f.frag_total) - 1, f.seq, None
        parts = self._asm.setdefault(k, {})
        parts[f.frag_idx] = f.payload
        bitmap = sum(1 << i for i in parts)
        if len(parts) == f.frag_total:
            self.delivered.add(k); del self._asm[k]
            return bitmap, f.seq, b"".join(parts[i] for i in range(f.frag_total))
        return bitmap, f.seq, None
