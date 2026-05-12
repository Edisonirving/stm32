import argparse
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = "[[[[0.485,0.456,0.406]]]]"
IMAGENET_STD = "[[[[0.229,0.224,0.225]]]]"


def parse_args():
    parser = argparse.ArgumentParser(description="Export binary drone classifier ONNX to TFLite for ESP32-S3.")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to ONNX classifier.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/cls_dataset_binary_airneg/train"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/binary_cls_airneg/tflite_export"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-calibration", type=int, default=64)
    parser.add_argument("--only-float", action="store_true", help="Export float32 TFLite only.")
    parser.add_argument(
        "--prefer",
        choices=("int8", "dynamic", "float16", "float32"),
        default="dynamic",
        help="Preferred TFLite variant when multiple exports are available.",
    )
    return parser.parse_args()


def iter_images(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def build_calibration_npy(dataset_dir: Path, image_size: int, limit: int, output_path: Path):
    samples = []
    for image_path in iter_images(dataset_dir):
        image = Image.open(image_path).convert("RGB").resize((image_size, image_size))
        arr = np.asarray(image, dtype=np.float32) / 255.0
        samples.append(arr)
        if len(samples) >= limit:
            break

    if not samples:
        raise RuntimeError(f"No calibration images found in: {dataset_dir}")

    data = np.stack(samples, axis=0).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, data)
    return output_path


def run_onnx2tf(onnx_path: Path, output_dir: Path, calibration_path: Path | None):
    scripts_dir = Path(sys.executable).resolve().parent / "Scripts"
    onnx2tf_exe = scripts_dir / "onnx2tf.exe"
    if not onnx2tf_exe.exists():
        raise FileNotFoundError(f"onnx2tf executable not found: {onnx2tf_exe}")

    cmd = [
        str(onnx2tf_exe),
        "-i",
        str(onnx_path.resolve()),
        "-o",
        str(output_dir.resolve()),
    ]

    if calibration_path is not None:
        cmd += [
            "-oiqt",
            "-qt",
            "per-channel",
            "-iqd",
            "int8",
            "-oqd",
            "int8",
            "-cind",
            "image",
            str(calibration_path.resolve()),
            IMAGENET_MEAN,
            IMAGENET_STD,
        ]

    result = subprocess.run(cmd, check=False, text=True)
    return result.returncode


def choose_preferred_tflite(produced_tflites: list[Path], prefer: str) -> Path:
    preference_order = {
        "int8": ("integer_quant", "int8"),
        "dynamic": ("dynamic_range_quant",),
        "float16": ("float16",),
        "float32": ("float32",),
    }

    for pattern in preference_order[prefer]:
        for candidate in produced_tflites:
            if pattern in candidate.name.lower():
                return candidate

    fallback_order = ("dynamic_range_quant", "float16", "float32")
    for pattern in fallback_order:
        for candidate in produced_tflites:
            if pattern in candidate.name.lower():
                return candidate

    return produced_tflites[0]


def convert_tflite_to_header(tflite_path: Path, header_path: Path, array_name: str):
    data = tflite_path.read_bytes()
    header_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        f"alignas(16) const unsigned char {array_name}[] = {{",
    ]

    for idx in range(0, len(data), 12):
        chunk = data[idx : idx + 12]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")

    lines += [
        "};",
        f"const unsigned int {array_name}_len = {len(data)};",
        "",
    ]
    header_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    calibration_path = None
    if not args.only_float:
        temp_root = output_dir.parent / "_calibration"
        temp_root.mkdir(parents=True, exist_ok=True)
        temp_dir = temp_root / f"tflite_calib_{uuid.uuid4().hex}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        calibration_path = build_calibration_npy(
            dataset_dir=args.dataset_dir.resolve(),
            image_size=args.image_size,
            limit=args.num_calibration,
            output_path=temp_dir / "calibration_images.npy",
        )

        return_code = run_onnx2tf(
            onnx_path=args.onnx.resolve(),
            output_dir=output_dir,
            calibration_path=calibration_path,
        )
    else:
        return_code = run_onnx2tf(
            onnx_path=args.onnx.resolve(),
            output_dir=output_dir,
            calibration_path=None,
        )

    produced_tflites = sorted(output_dir.glob("*.tflite"))
    if not produced_tflites:
        raise FileNotFoundError(
            f"No .tflite files found in: {output_dir}. onnx2tf exit code was {return_code}."
        )

    preferred = choose_preferred_tflite(produced_tflites, args.prefer)

    header_path = output_dir / "drone_no_drone_model.h"
    convert_tflite_to_header(preferred, header_path, "drone_no_drone_model")

    if return_code != 0:
        print(f"Warning: onnx2tf exited with code {return_code}, using the best available TFLite artifact.")
    print(f"TFLite export directory: {output_dir}")
    for candidate in produced_tflites:
        print(f"TFLite file: {candidate}")
    print(f"Preferred model: {preferred}")
    print(f"C header exported to: {header_path}")


if __name__ == "__main__":
    main()
