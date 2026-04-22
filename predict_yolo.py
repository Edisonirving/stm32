import argparse
import json
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLO drone detection on an image.")
    parser.add_argument("--source", type=Path, required=True, help="Image path.")
    parser.add_argument("--weights", type=Path, required=True, help="YOLO .pt or .onnx weights.")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args()


def main():
    args = parse_args()
    config_dir = Path(".ultralytics").resolve()
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)

    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()))
    results = model.predict(source=str(args.source.resolve()), conf=args.conf, imgsz=args.imgsz, verbose=False)
    result = results[0]

    detections = []
    if result.boxes is not None:
        names = result.names
        xyxy = result.boxes.xyxy.cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()
        classes = result.boxes.cls.cpu().tolist()
        for box, score, cls_idx in zip(xyxy, confs, classes):
            detections.append(
                {
                    "class_name": names[int(cls_idx)],
                    "confidence": float(score),
                    "bbox_xyxy": [float(v) for v in box],
                }
            )

    payload = {
        "source": str(args.source.resolve()),
        "detected": bool(detections),
        "predicted_class": "drone" if detections else "no_drone",
        "detections": detections,
        "num_detections": len(detections),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
