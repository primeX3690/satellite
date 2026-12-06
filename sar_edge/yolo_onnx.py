"""YOLOv8-format ONNX detector adapter (drop-in for the SAR pipeline's `detect(scene)`), plus a YOLO dataset exporter.

Why an adapter and not the model: PyTorch/Ultralytics were not installable where this repository was built, so no YOLOv8
weights exist here.  This module contains everything *around* the model that does not need PyTorch - tiling of large SAR
scenes, input normalisation, decoding of the standard Ultralytics output tensor, class-aware NMS, merging across tiles and the
conversion to the pipeline's candidate schema - and it is unit-tested against synthetic network outputs.  Training and export
are one command each on any machine with a GPU (scripts/train_yolov8_sar.py).

Ultralytics ONNX output (detect head, 1 class):  float32 [1, 4 + n_classes, N]   rows = cx, cy, w, h (input-pixel units), then
class scores in [0, 1]  (YOLOv8 has no separate objectness).  Input: float32 [1, 3, S, S] in [0, 1].
"""
from __future__ import annotations
import numpy as np
from . import preprocess as pp


def normalise_tile(sigma0: np.ndarray, lo_db=-30.0, hi_db=0.0) -> np.ndarray:
    """sigma0 (linear) -> [0,1] by clipping the dB image (the same mapping is used when exporting training chips)."""
    db = 10.0 * np.log10(np.maximum(sigma0, 1e-6))
    return np.clip((db - lo_db) / (hi_db - lo_db), 0.0, 1.0).astype(np.float32)


def decode(out: np.ndarray, conf: float = 0.25, cls: int | None = None, layout: str = "auto"):
    """[1, 4+nc, N] -> (boxes_xyxy [M,4], scores [M], classes [M]) above `conf`.
    layout: 'cf' = channels-first [4+nc, N] (Ultralytics default), 'cl' = [N, 4+nc], 'auto' guesses from the shape (only safe when N > 4+nc)."""
    o = np.asarray(out)
    o = o[0] if o.ndim == 3 else o
    if o.size == 0:                                                   # tile with no candidate rows
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    if layout == "cl" or (layout == "auto" and o.shape[0] > o.shape[1]):   # [N, 4+nc] -> [4+nc, N]
        o = o.T
    boxes, sc = o[:4].T, o[4:].T
    cl = sc.argmax(1); s = sc.max(1)
    keep = s >= conf
    if cls is not None:
        keep &= cl == cls
    b = boxes[keep]; s = s[keep]; cl = cl[keep]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) if len(b) else np.zeros((0, 4))
    return xyxy, s, cl


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray | None = None, iou_thr: float = 0.5):
    """Greedy class-aware non-maximum suppression; returns kept indices (highest score first)."""
    order = np.argsort(-scores); keep = []
    classes = np.zeros(len(scores), int) if classes is None else classes
    while len(order):
        i = order[0]; keep.append(int(i))
        if len(order) == 1:
            break
        rest = order[1:]
        ov = iou_matrix(boxes[i:i + 1], boxes[rest])[0]
        order = rest[~((ov > iou_thr) & (classes[rest] == classes[i]))]
    return keep


def tile_origins(n: int, size: int, overlap: int):
    if n <= size:
        return [0]
    step = size - overlap
    o = list(range(0, n - size + 1, step))
    if o[-1] != n - size:
        o.append(n - size)
    return o


class OnnxYoloDetector:
    """detect(scene) -> (None, candidates) with the schema the insight pipeline expects (r, c, area, p)."""

    def __init__(self, session, tile: int = 640, overlap: int = 64, conf: float = 0.25, iou: float = 0.5, input_name: str | None = None):
        self.sess, self.S, self.ov, self.conf, self.iou = session, tile, overlap, conf, iou
        self.inp = input_name or session.get_inputs()[0].name

    @classmethod
    def from_file(cls, path: str, **kw):
        import onnxruntime as ort
        return cls(ort.InferenceSession(path, providers=["CPUExecutionProvider"]), **kw)

    def detect(self, scene):
        sigma0 = pp.calibrate_sigma0(scene.dn)
        img = normalise_tile(sigma0)
        H, W = img.shape; S = self.S
        B, Sc = [], []
        for r0 in tile_origins(H, S, self.ov):
            for c0 in tile_origins(W, S, self.ov):
                tile = np.zeros((S, S), np.float32); crop = img[r0:r0 + S, c0:c0 + S]
                tile[:crop.shape[0], :crop.shape[1]] = crop
                out = self.sess.run(None, {self.inp: np.repeat(tile[None, None], 3, axis=1)})[0]
                b, s, _ = decode(out, self.conf, layout="cf")
                if len(b):
                    b = b + np.array([c0, r0, c0, r0], np.float32)
                    B.append(b); Sc.append(s)
        if not B:
            return None, []
        B = np.concatenate(B); Sc = np.concatenate(Sc)
        keep = nms(B, Sc, None, self.iou)                              # also removes duplicates from overlapping tiles
        cands = []
        for i in keep:
            x1, y1, x2, y2 = B[i]
            r, c = (y1 + y2) / 2, (x1 + x2) / 2
            if 0 <= r < H and 0 <= c < W:
                cands.append(dict(r=float(r), c=float(c), area=float((x2 - x1) * (y2 - y1)), p=float(Sc[i])))
        return None, cands


# ------------------------------------------------------------------------------------------ YOLO dataset export
def export_yolo_dataset(out_dir: str, n_series: int = 20, size: int = 768, seed0: int = 5000, box_pad: int = 4, val_every: int = 5):
    """Render synthetic SAR revisit series to 8-bit PNG chips + YOLO label files (class 0 = ship) and write data.yaml.

    The labels are exact for this simulator only.  For a real detector use xView3-SAR / SSDD / HRSID chips instead and keep
    this synthetic set only as pre-training data."""
    import pathlib, cv2
    from .ingest import synth_series
    root = pathlib.Path(out_dir)
    for sp in ("train", "val"):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True); (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
    n = 0
    for s in range(n_series):
        for k, f in enumerate(synth_series(size, 3, seed=seed0 + s)):
            img = (normalise_tile(pp.calibrate_sigma0(f.scene.dn)) * 255).astype(np.uint8)
            split = "val" if (s % val_every == val_every - 1) else "train"
            name = f"s{s:03d}_f{k}"
            cv2.imwrite(str(root / "images" / split / f"{name}.png"), img)
            lines = []
            for sh in f.scene.ships:
                w = h = max(sh["len_px"], 4) + box_pad
                lines.append(f"0 {sh['c'] / size:.6f} {sh['r'] / size:.6f} {w / size:.6f} {h / size:.6f}")
            (root / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n += 1
    (root / "data.yaml").write_text(f"path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: ship\n")
    return n
