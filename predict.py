import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description="Run drone image prediction.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="PyTorch checkpoint path.")
    parser.add_argument("--onnx", type=Path, help="ONNX model path.")
    parser.add_argument("--labels", type=Path, help="Optional labels.json path for ONNX inference.")
    return parser.parse_args()


def preprocess(image_path: Path, image_size: int):
    image = Image.open(image_path).convert("RGB").resize((image_size, image_size))
    arr = np.asarray(image).astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, 0)
    return arr


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def predict_onnx(model_path: Path, image_path: Path):
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    image_size = 224
    inputs = preprocess(image_path, image_size)
    logits = session.run(None, {"image": inputs})[0]
    probs = softmax(logits)[0]
    return probs.tolist()


def predict_torch(model_path: Path, image_path: Path):
    import torch
    from torch import nn
    from torchvision import models

    checkpoint = torch.load(model_path, map_location="cpu")
    classes = checkpoint["classes"]
    image_size = checkpoint.get("image_size", 224)

    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    inputs = torch.from_numpy(preprocess(image_path, image_size))
    with torch.no_grad():
        logits = model(inputs).numpy()
    probs = softmax(logits)[0]
    return probs.tolist(), classes


def resolve_labels_path(onnx_path: Path, explicit_labels: Path | None):
    if explicit_labels:
        return explicit_labels

    candidates = [
        onnx_path.with_name("labels.json"),
        onnx_path.parent.parent / "labels.json",
        Path("outputs") / "labels.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "labels.json not found. Pass --labels explicitly or place labels.json next to the ONNX model."
    )


def main():
    args = parse_args()

    if bool(args.checkpoint) == bool(args.onnx):
        raise ValueError("Provide exactly one of --checkpoint or --onnx.")

    if args.onnx:
        label_path = resolve_labels_path(args.onnx.resolve(), args.labels.resolve() if args.labels else None)
        classes = json.loads(label_path.read_text(encoding="utf-8"))["classes"]
        probs = predict_onnx(args.onnx, args.image)
    else:
        probs, classes = predict_torch(args.checkpoint, args.image)

    best_idx = int(np.argmax(probs))
    result = {
        "image": str(args.image.resolve()),
        "predicted_class": classes[best_idx],
        "confidence": float(probs[best_idx]),
        "all_scores": {cls: float(score) for cls, score in zip(classes, probs)},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
