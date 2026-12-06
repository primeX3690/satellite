"""Compact CNN chip classifier: numpy training -> ONNX export -> onnxruntime (fp32 / static int8) with channel pruning.

Network (24x24 clutter-normalised chip): Conv3x3(1->C1)+ReLU -> MaxPool2 -> Conv3x3(C1->C2)+ReLU -> GlobalAvgPool ->
Dense(C2->1) -> Sigmoid. Trained with Adam on dihedral-augmented chips (no deep-learning framework needed on the build
machine). The ONNX file is what a flight runtime (onnxruntime / TFLite-micro style engines) would load; the same path
loads larger detector exports (e.g. YOLO-family models trained elsewhere).
"""
from __future__ import annotations
import io
import time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from . import detector as dt

CHIP = dt.CHIP


def _conv_fwd(x, w, b):
    win = swv(x, (3, 3), axis=(2, 3))                                  # (N,C,H',W',3,3)
    return np.einsum("nchwij,ocij->nohw", win, w, optimize=True) + b[None, :, None, None], win


def _conv_bwd(win, w, dout, x_shape):
    dw = np.einsum("nchwij,nohw->ocij", win, dout, optimize=True)
    db = dout.sum(axis=(0, 2, 3))
    dp = np.pad(dout, ((0, 0), (0, 0), (2, 2), (2, 2)))
    dx = np.einsum("nohwij,ocij->nchw", swv(dp, (3, 3), axis=(2, 3)), w[:, :, ::-1, ::-1], optimize=True)
    return dx, dw, db


def _pool_fwd(x):
    N, C, H, W = x.shape
    H2, W2 = H // 2, W // 2
    xr = x[:, :, :H2 * 2, :W2 * 2].reshape(N, C, H2, 2, W2, 2)
    out = xr.max(axis=(3, 5))
    mask = (xr == out[:, :, :, None, :, None])
    mask = mask / np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1)
    return out, mask


def _pool_bwd(dout, mask, x_shape):
    N, C, H, W = x_shape
    H2, W2 = H // 2, W // 2
    dx = np.zeros(x_shape)
    dx[:, :, :H2 * 2, :W2 * 2] = (mask * dout[:, :, :, None, :, None]).reshape(N, C, H2 * 2, W2 * 2)
    return dx


class CNN:
    def __init__(self, c1=8, c2=16, seed=0):
        r = np.random.default_rng(seed)
        self.p = {"w1": r.normal(0, np.sqrt(2 / 9), (c1, 1, 3, 3)), "b1": np.zeros(c1),
                  "w2": r.normal(0, np.sqrt(2 / (9 * c1)), (c2, c1, 3, 3)), "b2": np.zeros(c2),
                  "w3": r.normal(0, np.sqrt(2 / c2), (c2, 1)), "b3": np.zeros(1)}

    @property
    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def forward(self, x, cache=False):
        p = self.p
        z1, win1 = _conv_fwd(x, p["w1"], p["b1"]); a1 = np.maximum(z1, 0)
        pl, mask = _pool_fwd(a1)
        z2, win2 = _conv_fwd(pl, p["w2"], p["b2"]); a2 = np.maximum(z2, 0)
        g = a2.mean(axis=(2, 3))
        logit = (g @ p["w3"] + p["b3"])[:, 0]
        prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
        if cache:
            return prob, (x, z1, win1, a1, pl, mask, z2, win2, a2, g)
        return prob

    def grads(self, x, y):
        p = self.p
        prob, (x, z1, win1, a1, pl, mask, z2, win2, a2, g) = self.forward(x, cache=True)
        n = len(y)
        dl = (prob - y) / n
        gw3 = g.T @ dl[:, None]; gb3 = np.array([dl.sum()])
        dg = dl[:, None] @ p["w3"].T
        da2 = np.broadcast_to(dg[:, :, None, None] / (a2.shape[2] * a2.shape[3]), a2.shape)
        dz2 = da2 * (z2 > 0)
        dpl, gw2, gb2 = _conv_bwd(win2, p["w2"], dz2, pl.shape)
        da1 = _pool_bwd(dpl, mask, a1.shape)
        dz1 = da1 * (z1 > 0)
        _, gw1, gb1 = _conv_bwd(win1, p["w1"], dz1, x.shape)
        loss = float(-np.mean(y * np.log(prob + 1e-9) + (1 - y) * np.log(1 - prob + 1e-9)))
        return loss, {"w1": gw1, "b1": gb1, "w2": gw2, "b2": gb2, "w3": gw3, "b3": gb3}

    def fit(self, X, y, epochs=25, bs=128, lr=2e-3, seed=0, verbose=False):
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}; s = {k: np.zeros_like(v) for k, v in self.p.items()}
        t = 0
        for ep in range(epochs):
            idx = rng.permutation(len(y)); tot = 0.0
            for i in range(0, len(y), bs):
                b = idx[i:i + bs]
                loss, g = self.grads(X[b], y[b]); tot += loss * len(b); t += 1
                for k in self.p:
                    m[k] = 0.9 * m[k] + 0.1 * g[k]; s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
                    self.p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(s[k] / (1 - 0.999 ** t)) + 1e-8)
            if verbose:
                print(ep, tot / len(y))
        return self

    def prune(self, keep: float):
        """Structured pruning: drop the conv2 channels (and then conv1 filters) with the smallest L1 norms."""
        p = self.p
        c2 = max(int(round(p["w2"].shape[0] * keep)), 2)
        k2 = np.sort(np.argsort(-np.abs(p["w2"]).sum(axis=(1, 2, 3)))[:c2])
        p["w2"], p["b2"], p["w3"] = p["w2"][k2], p["b2"][k2], p["w3"][k2]
        c1 = max(int(round(p["w1"].shape[0] * keep)), 2)
        k1 = np.sort(np.argsort(-(np.abs(p["w1"]).sum(axis=(1, 2, 3)) + np.abs(p["w2"]).sum(axis=(0, 2, 3))[: p["w1"].shape[0]]))[:c1])
        p["w1"], p["b1"], p["w2"] = p["w1"][k1], p["b1"][k1], p["w2"][:, k1]
        return self


def chips_from_features(X):
    return X[:, :CHIP * CHIP].reshape(-1, 1, CHIP, CHIP).astype(np.float32)


def augment_chips(C, y):
    outs, ys = [], []
    for k in range(4):
        for fl in (False, True):
            c = np.rot90(C, k, axes=(2, 3)); c = c[:, :, :, ::-1] if fl else c
            outs.append(np.ascontiguousarray(c)); ys.append(y)
    return np.concatenate(outs), np.concatenate(ys).astype(np.float64)


# ------------------------------------------------------------------------------------------------- ONNX
def to_onnx(model: CNN) -> bytes:
    import onnx
    from onnx import helper, TensorProto, numpy_helper as nh
    p = {k: v.astype(np.float32) for k, v in model.p.items()}
    inits = [nh.from_array(p["w1"], "w1"), nh.from_array(p["b1"], "b1"), nh.from_array(p["w2"], "w2"), nh.from_array(p["b2"], "b2"),
             nh.from_array(p["w3"].T.copy(), "w3"), nh.from_array(p["b3"], "b3")]          # Gemm(transB=1): (1,C2)
    nodes = [helper.make_node("Conv", ["chip", "w1", "b1"], ["z1"], kernel_shape=[3, 3]), helper.make_node("Relu", ["z1"], ["a1"]),
             helper.make_node("MaxPool", ["a1"], ["pl"], kernel_shape=[2, 2], strides=[2, 2]),
             helper.make_node("Conv", ["pl", "w2", "b2"], ["z2"], kernel_shape=[3, 3]), helper.make_node("Relu", ["z2"], ["a2"]),
             helper.make_node("GlobalAveragePool", ["a2"], ["g"]), helper.make_node("Flatten", ["g"], ["gf"], axis=1),
             helper.make_node("Gemm", ["gf", "w3", "b3"], ["logit"], transB=1), helper.make_node("Sigmoid", ["logit"], ["p"])]
    g = helper.make_graph(nodes, "chip_cnn", [helper.make_tensor_value_info("chip", TensorProto.FLOAT, ["N", 1, CHIP, CHIP])],
                          [helper.make_tensor_value_info("p", TensorProto.FLOAT, ["N", 1])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    onnx.checker.check_model(m)
    return m.SerializeToString()


def quantize_int8(onnx_bytes: bytes, calib_chips: np.ndarray, workdir: str) -> bytes:
    """Static int8 quantisation (QDQ, per-channel weights) calibrated on real chips."""
    import os
    from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat

    class R(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"chip": calib_chips[i:i + 64]} for i in range(0, min(len(calib_chips), 1024), 64)])

        def get_next(self):
            return next(self.it, None)

    src, dst = os.path.join(workdir, "f32.onnx"), os.path.join(workdir, "int8.onnx")
    open(src, "wb").write(onnx_bytes)
    quantize_static(src, dst, R(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True)
    return open(dst, "rb").read()


class OnnxChipClassifier:
    """Drop-in for ChipClassifier inside SarPipeline: takes the standard feature matrix, uses its chip part."""

    def __init__(self, onnx_fp32: bytes, onnx_int8: bytes | None = None):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        self.s32 = ort.InferenceSession(onnx_fp32, so, providers=["CPUExecutionProvider"])
        self.s8 = ort.InferenceSession(onnx_int8, so, providers=["CPUExecutionProvider"]) if onnx_int8 else None
        self.bytes32, self.bytes8 = len(onnx_fp32), len(onnx_int8) if onnx_int8 else 0

    def _run(self, s, X):
        C = chips_from_features(X)
        out = [s.run(None, {"chip": C[i:i + 256]})[0][:, 0] for i in range(0, len(C), 256)]
        return np.concatenate(out) if out else np.zeros(0)

    def predict_proba_fp32(self, X): return self._run(self.s32, X)
    def predict_proba_int8(self, X): return self._run(self.s8 or self.s32, X)
    def model_bytes_int8(self): return self.bytes8 or self.bytes32


def latency_ms_per_chip(session, chips, reps=5):
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        session.run(None, {"chip": chips})
        best = min(best, time.perf_counter() - t)
    return best / len(chips) * 1000
