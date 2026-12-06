"""Train a YOLOv8-nano ship detector for the orbital-prime SAR pipeline and export it to ONNX.

NOT executed by the repository authors (needs PyTorch + Ultralytics, ideally a GPU).  Steps:

    pip install ultralytics onnx onnxruntime
    # 1) pre-training data from the simulator (cheap) ...
    python scripts/train_yolov8_sar.py --export-synth data/yolo_synth --series 40
    # 2) ... then REAL chips: xView3-SAR / SSDD / HRSID converted to the same layout (images/{train,val}, labels/{train,val}, data.yaml)
    python scripts/train_yolov8_sar.py --data data/yolo_real/data.yaml --epochs 100 --imgsz 640 --out runs/sar_nano
    # 3) use it in the pipeline
    python -c "from sar_edge.yolo_onnx import OnnxYoloDetector; d = OnnxYoloDetector.from_file('runs/sar_nano/train/weights/best.onnx')"

Edge sizing notes: yolov8n is ~3.2 M parameters (~6 MB fp16).  The in-repo MLP chip classifier is far smaller; the point of the
M1 study is to *measure* the recall/size/latency trade between the two on the same real chips, not to assume YOLO wins.
"""
import argparse, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-synth"); ap.add_argument("--series", type=int, default=40)
    ap.add_argument("--data"); ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="runs/sar_nano"); ap.add_argument("--model", default="yolov8n.pt")
    a = ap.parse_args()
    if a.export_synth:
        from sar_edge.yolo_onnx import export_yolo_dataset
        print("chips written:", export_yolo_dataset(a.export_synth, n_series=a.series)); return 0
    if not a.data:
        ap.error("--data or --export-synth required")
    from ultralytics import YOLO                                  # imported late: heavy dependency
    m = YOLO(a.model)
    m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, project=a.out, name="train", fliplr=0.5, flipud=0.5, mosaic=1.0,
            hsv_h=0.0, hsv_s=0.0)                                  # SAR is single-channel amplitude: colour augmentation is meaningless
    best = YOLO(f"{a.out}/train/weights/best.pt")
    best.export(format="onnx", imgsz=a.imgsz, simplify=True, opset=17, dynamic=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
