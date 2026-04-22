import argparse
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Export a YOLO detector to ONNX.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config_dir = Path(".ultralytics").resolve()
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)

    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()))
    result = model.export(format="onnx", imgsz=args.imgsz, half=args.half)
    print(f"YOLO ONNX export saved to: {result}")


if __name__ == "__main__":
    main()
