import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time webcam drone detection with YOLO.")
    parser.add_argument("--weights", type=Path, required=True, help="YOLO .pt or .onnx weights.")
    parser.add_argument("--cls-onnx", type=Path, default=Path("outputs/binary_cls_airneg/drone_no_drone.onnx"))
    parser.add_argument("--cls-labels", type=Path, default=Path("outputs/binary_cls_airneg/labels.json"))
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--cls-image-size", type=int, default=224)
    parser.add_argument("--cls-threshold", type=float, default=0.7, help="Binary classifier confidence threshold.")
    parser.add_argument("--box-margin", type=float, default=0.15, help="Expand detector boxes by this ratio for recheck.")
    parser.add_argument("--stable-frames", type=int, default=3, help="Frames required to switch into drone state.")
    parser.add_argument("--release-frames", type=int, default=4, help="Frames required to switch back to no_drone.")
    parser.add_argument(
        "--min-box-area-ratio",
        type=float,
        default=0.0025,
        help="Ignore detections smaller than this ratio of the frame area.",
    )
    return parser.parse_args()


def draw_header(frame, label: str, confidence: float, fps: float, detection_count: int):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (430, 110), (15, 20, 25), thickness=-1)
    frame[:] = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)
    cv2.putText(frame, f"Prediction: {label}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 170), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"Confidence: {confidence:.2%}    Detections: {detection_count}    FPS: {fps:.1f}",
        (24, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )


def draw_verified_boxes(frame, detections):
    for detection in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in detection["box"]]
        det_conf = detection["det_conf"]
        cls_conf = detection["cls_conf"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), 2)
        text = f"drone d={det_conf:.2f} c={cls_conf:.2f}"
        cv2.putText(frame, text, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 170), 2, cv2.LINE_AA)


def filter_boxes(result, min_area_ratio: float, frame_area: float):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.cpu().tolist()
    confs = boxes.conf.cpu().tolist()
    filtered = []
    for box, score in zip(xyxy, confs):
        x1, y1, x2, y2 = box
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if frame_area <= 0:
            continue
        if area / frame_area < min_area_ratio:
            continue
        filtered.append((box, float(score)))
    return filtered


def load_classifier(labels_path: Path, onnx_path: Path):
    if not labels_path.exists() or not onnx_path.exists():
        return None, None

    import onnxruntime as ort

    data = json.loads(labels_path.read_text(encoding="utf-8"))
    classes = data.get("classes") or []
    if not classes:
        return None, None
    session = ort.InferenceSession(str(onnx_path.resolve()), providers=["CPUExecutionProvider"])
    return session, classes


def softmax(x: np.ndarray):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def preprocess_crop(crop: np.ndarray, image_size: int):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0).astype(np.float32)


def expand_box(box, frame_shape, margin_ratio: float):
    x1, y1, x2, y2 = box
    h, w = frame_shape[:2]
    box_w = x2 - x1
    box_h = y2 - y1
    margin_x = box_w * margin_ratio
    margin_y = box_h * margin_ratio
    return (
        max(0.0, x1 - margin_x),
        max(0.0, y1 - margin_y),
        min(float(w), x2 + margin_x),
        min(float(h), y2 + margin_y),
    )


def verify_detections(filtered_boxes, frame, cls_session, cls_classes, cls_threshold: float, cls_image_size: int, box_margin: float):
    verified = []
    drone_index = cls_classes.index("drone") if cls_classes and "drone" in cls_classes else 0
    for box, det_conf in filtered_boxes:
        ex1, ey1, ex2, ey2 = expand_box(box, frame.shape, margin_ratio=box_margin)
        x1, y1, x2, y2 = [int(round(v)) for v in (ex1, ey1, ex2, ey2)]
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        if cls_session is None or not cls_classes:
            cls_conf = det_conf
            verified.append({"box": box, "det_conf": det_conf, "cls_conf": cls_conf, "combined_conf": det_conf})
            continue

        logits = cls_session.run(None, {"image": preprocess_crop(crop, cls_image_size)})[0]
        probs = softmax(logits)[0]
        cls_conf = float(probs[drone_index])
        if cls_conf < cls_threshold:
            continue
        verified.append(
            {
                "box": box,
                "det_conf": det_conf,
                "cls_conf": cls_conf,
                "combined_conf": det_conf * cls_conf,
            }
        )
    return verified


def main():
    args = parse_args()
    config_dir = Path(".ultralytics").resolve()
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)

    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()))
    cls_session, cls_classes = load_classifier(args.cls_labels.resolve(), args.cls_onnx.resolve())

    cap = cv2.VideoCapture(args.camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {args.camera_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    prev_time = time.perf_counter()
    save_dir = Path("outputs/yolo_camera_captures")
    save_dir.mkdir(parents=True, exist_ok=True)

    print("YOLO camera started.")
    print("Press Q to quit, S to save the current frame.")
    stable_label = "no_drone"
    stable_conf = 1.0
    detect_streak = 0
    clear_streak = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read a frame from the camera.")
            break

        result = model.predict(source=frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        plotted = frame.copy()
        frame_area = float(frame.shape[0] * frame.shape[1])
        filtered_boxes = filter_boxes(result, min_area_ratio=args.min_box_area_ratio, frame_area=frame_area)
        verified_boxes = verify_detections(
            filtered_boxes=filtered_boxes,
            frame=frame,
            cls_session=cls_session,
            cls_classes=cls_classes,
            cls_threshold=args.cls_threshold,
            cls_image_size=args.cls_image_size,
            box_margin=args.box_margin,
        )
        draw_verified_boxes(plotted, verified_boxes)

        now = time.perf_counter()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        count = len(verified_boxes)
        if count > 0:
            detect_streak += 1
            clear_streak = 0
            best_conf = max(detection["combined_conf"] for detection in verified_boxes)
            if stable_label == "no_drone" and detect_streak >= args.stable_frames:
                stable_label = "drone"
                stable_conf = best_conf
            elif stable_label == "drone":
                stable_conf = best_conf
            border_color = (0, 140, 255)
        else:
            detect_streak = 0
            clear_streak += 1
            best_conf = 1.0
            if stable_label == "drone" and clear_streak >= args.release_frames:
                stable_label = "no_drone"
                stable_conf = 1.0
            border_color = (80, 200, 80)

        displayed_conf = stable_conf if stable_label == "drone" else 1.0
        draw_header(plotted, stable_label, displayed_conf, fps, count)
        cv2.rectangle(plotted, (0, 0), (plotted.shape[1] - 1, plotted.shape[0] - 1), border_color, 4)

        cv2.imshow("YOLO Drone Detection", plotted)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("s"), ord("S")):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            out_path = save_dir / f"{timestamp}_{stable_label}.jpg"
            cv2.imwrite(str(out_path), plotted)
            print(f"Saved frame to: {out_path.resolve()}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
