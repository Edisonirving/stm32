import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time drone recognition from a webcam.")
    parser.add_argument("--onnx", type=Path, default=Path("outputs/drone_classifier.onnx"))
    parser.add_argument("--labels", type=Path, default=Path("outputs/labels.json"))
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--threshold", type=float, default=0.55, help="Minimum confidence to trust a prediction.")
    parser.add_argument("--smoothing", type=int, default=5, help="Number of recent frames to average.")
    return parser.parse_args()


def load_labels(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Labels file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    classes = data.get("classes")
    if not classes:
        raise ValueError("labels.json does not contain a valid 'classes' list.")
    return classes


def is_negative_class(label: str):
    normalized = label.strip().lower()
    return normalized in {"no_drone", "no drone", "background", "negative"}


def preprocess(frame: np.ndarray, image_size: int):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0).astype(np.float32)


def softmax(x: np.ndarray):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def draw_panel(frame: np.ndarray, classes, probs, fps: float, threshold: float):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (520, 220), (15, 20, 25), thickness=-1)
    frame[:] = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

    best_idx = int(np.argmax(probs))
    best_prob = float(probs[best_idx])
    best_label = classes[best_idx] if best_prob >= threshold else "Uncertain"

    header = f"Prediction: {best_label}"
    detail = f"Confidence: {best_prob:.2%}    FPS: {fps:.1f}"
    hint = "Keys: Q quit | S save frame"

    cv2.putText(frame, header, (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 170), 2, cv2.LINE_AA)
    cv2.putText(frame, detail, (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(frame, hint, (24, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1, cv2.LINE_AA)

    start_y = 144
    bar_x = 230
    bar_w = 240
    for idx, (label, score) in enumerate(zip(classes, probs)):
        y = start_y + idx * 18
        cv2.putText(frame, f"{label[:22]:<22}", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (bar_x, y - 10), (bar_x + bar_w, y), (65, 65, 65), 1)
        fill_w = int(bar_w * float(score))
        cv2.rectangle(frame, (bar_x, y - 10), (bar_x + fill_w, y), (0, 200, 255), -1)
        cv2.putText(frame, f"{float(score):.1%}", (bar_x + bar_w + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    return best_idx, best_prob


def main():
    args = parse_args()

    import onnxruntime as ort

    classes = load_labels(args.labels.resolve())
    session = ort.InferenceSession(str(args.onnx.resolve()), providers=["CPUExecutionProvider"])

    cap = cv2.VideoCapture(args.camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {args.camera_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    history = deque(maxlen=max(args.smoothing, 1))
    save_dir = Path("outputs/camera_captures")
    save_dir.mkdir(parents=True, exist_ok=True)

    prev_time = time.perf_counter()

    print("Camera started.")
    print("Press Q to quit, S to save the current frame.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read a frame from the camera.")
            break

        inputs = preprocess(frame, args.image_size)
        logits = session.run(None, {"image": inputs})[0]
        probs = softmax(logits)[0]
        history.append(probs)
        display_probs = np.mean(np.stack(history, axis=0), axis=0)

        now = time.perf_counter()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        best_idx, best_prob = draw_panel(frame, classes, display_probs, fps, args.threshold)

        if is_negative_class(classes[best_idx]) or best_prob < args.threshold:
            border_color = (80, 200, 80)
        else:
            border_color = (0, 140, 255)
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), border_color, 4)

        cv2.imshow("Drone Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("s"), ord("S")):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            predicted = classes[best_idx] if best_prob >= args.threshold else "uncertain"
            out_path = save_dir / f"{timestamp}_{predicted.replace(' ', '_')}.jpg"
            cv2.imwrite(str(out_path), frame)
            print(f"Saved frame to: {out_path.resolve()}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
