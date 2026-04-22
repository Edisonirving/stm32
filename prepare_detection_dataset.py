import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Build a more robust YOLO drone dataset with hard negatives.")
    parser.add_argument("--source", type=Path, default=Path("data/yolo_drone_detection"))
    parser.add_argument("--background-dir", type=Path, default=Path("data/cls_dataset_binary"))
    parser.add_argument(
        "--extra-negative-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional directory roots that contain negative-only images. Images are added with empty labels.",
    )
    parser.add_argument("--output", type=Path, default=Path("data/yolo_drone_detection_robust"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-hard-negatives-per-image", type=int, default=1)
    parser.add_argument("--eval-hard-negatives-per-image", type=int, default=0)
    parser.add_argument("--background-crops-per-image", type=int, default=2)
    parser.add_argument("--min-crop-size", type=int, default=160)
    return parser.parse_args()


def iter_images(directory: Path):
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def read_image(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: Path, image):
    suffix = path.suffix or ".jpg"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for: {path}")
    encoded.tofile(str(path))


def parse_yolo_boxes(label_path: Path, width: int, height: int):
    boxes = []
    if not label_path.exists():
        return boxes

    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, box_w, box_h = map(float, parts)
        x1 = max(0.0, (cx - box_w / 2.0) * width)
        y1 = max(0.0, (cy - box_h / 2.0) * height)
        x2 = min(float(width), (cx + box_w / 2.0) * width)
        y2 = min(float(height), (cy + box_h / 2.0) * height)
        boxes.append((x1, y1, x2, y2))
    return boxes


def crop_iou(crop_box, gt_box):
    ax1, ay1, ax2, ay2 = crop_box
    bx1, by1, bx2, by2 = gt_box
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    crop_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    gt_area = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter_area / (crop_area + gt_area - inter_area)


def crop_is_safe(crop_box, gt_boxes, max_iou=0.01):
    return all(crop_iou(crop_box, gt_box) <= max_iou for gt_box in gt_boxes)


def candidate_crops(width: int, height: int, min_crop_size: int, rng: random.Random):
    short_side = min(width, height)
    long_side = max(width, height)
    base_sizes = [
        max(min_crop_size, int(short_side * 0.28)),
        max(min_crop_size, int(short_side * 0.38)),
        max(min_crop_size, int(short_side * 0.5)),
    ]
    anchors = [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (1.0, 1.0),
        (0.5, 0.0),
        (0.5, 1.0),
        (0.0, 0.5),
        (1.0, 0.5),
        (0.5, 0.5),
    ]

    results = []
    for size in base_sizes:
        crop_w = min(width, size if width <= height else min(long_side, int(size * 1.15)))
        crop_h = min(height, size if height <= width else min(long_side, int(size * 1.15)))
        max_x = max(0, width - crop_w)
        max_y = max(0, height - crop_h)
        for ax, ay in anchors:
            x1 = int(round(max_x * ax))
            y1 = int(round(max_y * ay))
            results.append((x1, y1, x1 + crop_w, y1 + crop_h))

    for _ in range(18):
        crop_w = rng.randint(max(min_crop_size, int(short_side * 0.24)), min(width, max(min_crop_size + 4, int(short_side * 0.6))))
        crop_h = rng.randint(max(min_crop_size, int(short_side * 0.24)), min(height, max(min_crop_size + 4, int(short_side * 0.6))))
        x1 = rng.randint(0, max(0, width - crop_w))
        y1 = rng.randint(0, max(0, height - crop_h))
        results.append((x1, y1, x1 + crop_w, y1 + crop_h))

    return results


def write_empty_label(label_path: Path):
    label_path.write_text("", encoding="utf-8")


def copy_source_split(source_root: Path, output_root: Path, split: str):
    source_images = source_root / split / "images"
    source_labels = source_root / split / "labels"
    out_images = output_root / split / "images"
    out_labels = output_root / split / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    image_count = 0
    for image_path in iter_images(source_images):
        shutil.copy2(image_path, out_images / image_path.name)
        label_path = source_labels / f"{image_path.stem}.txt"
        target_label = out_labels / f"{image_path.stem}.txt"
        if label_path.exists():
            shutil.copy2(label_path, target_label)
        else:
            write_empty_label(target_label)
        image_count += 1
    return image_count


def add_background_images(background_root: Path, output_root: Path, split: str, split_alias: str, crops_per_image: int, min_crop_size: int):
    src_dir = background_root / split_alias / "no_drone"
    if not src_dir.exists():
        return 0

    out_images = output_root / split / "images"
    out_labels = output_root / split / "labels"
    added = 0
    rng = random.Random(1000 + len(split))

    for image_path in iter_images(src_dir):
        image = read_image(image_path)
        if image is None:
            continue

        background_name = f"bg_{image_path.stem}{image_path.suffix.lower()}"
        shutil.copy2(image_path, out_images / background_name)
        write_empty_label(out_labels / f"bg_{image_path.stem}.txt")
        added += 1

        height, width = image.shape[:2]
        valid_crops = candidate_crops(width, height, min_crop_size=min_crop_size, rng=rng)
        crop_index = 0
        for crop_box in valid_crops:
            if crop_index >= crops_per_image:
                break
            x1, y1, x2, y2 = crop_box
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            if crop.shape[0] < min_crop_size // 2 or crop.shape[1] < min_crop_size // 2:
                continue
            crop_name = f"bgcrop_{image_path.stem}_{crop_index:02d}{image_path.suffix.lower()}"
            write_image(out_images / crop_name, crop)
            write_empty_label(out_labels / f"bgcrop_{image_path.stem}_{crop_index:02d}.txt")
            crop_index += 1
            added += 1

    return added


def add_extra_negative_images(extra_roots, output_root: Path, split: str, crops_per_image: int, min_crop_size: int):
    out_images = output_root / split / "images"
    out_labels = output_root / split / "labels"
    rng = random.Random(5000 + len(split))
    added = 0

    for root in extra_roots:
        src_dir = root / split
        if not src_dir.exists():
            continue

        for image_path in src_dir.rglob("*"):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            image = read_image(image_path)
            if image is None:
                continue

            stem_prefix = image_path.relative_to(src_dir).as_posix().replace("/", "_").replace(" ", "_")
            background_name = f"airneg_{stem_prefix}"
            target_image_path = out_images / f"{background_name}{image_path.suffix.lower()}"
            shutil.copy2(image_path, target_image_path)
            write_empty_label(out_labels / f"{background_name}.txt")
            added += 1

            height, width = image.shape[:2]
            valid_crops = candidate_crops(width, height, min_crop_size=min_crop_size, rng=rng)
            crop_index = 0
            for crop_box in valid_crops:
                if crop_index >= crops_per_image:
                    break
                x1, y1, x2, y2 = crop_box
                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                if crop.shape[0] < min_crop_size // 2 or crop.shape[1] < min_crop_size // 2:
                    continue
                crop_name = f"aircrop_{stem_prefix}_{crop_index:02d}{image_path.suffix.lower()}"
                write_image(out_images / crop_name, crop)
                write_empty_label(out_labels / f"aircrop_{stem_prefix}_{crop_index:02d}.txt")
                crop_index += 1
                added += 1

    return added


def add_hard_negative_crops(source_root: Path, output_root: Path, split: str, per_image: int, min_crop_size: int, seed: int):
    if per_image <= 0:
        return 0

    source_images = source_root / split / "images"
    source_labels = source_root / split / "labels"
    out_images = output_root / split / "images"
    out_labels = output_root / split / "labels"
    rng = random.Random(seed)
    added = 0

    for image_path in iter_images(source_images):
        image = read_image(image_path)
        if image is None:
            continue

        height, width = image.shape[:2]
        label_path = source_labels / f"{image_path.stem}.txt"
        gt_boxes = parse_yolo_boxes(label_path, width=width, height=height)
        if not gt_boxes:
            continue

        crop_count = 0
        for candidate in candidate_crops(width, height, min_crop_size=min_crop_size, rng=rng):
            if crop_count >= per_image:
                break
            if not crop_is_safe(candidate, gt_boxes):
                continue
            x1, y1, x2, y2 = candidate
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            if crop.shape[0] < min_crop_size // 2 or crop.shape[1] < min_crop_size // 2:
                continue
            crop_name = f"hardneg_{image_path.stem}_{crop_count:02d}{image_path.suffix.lower()}"
            write_image(out_images / crop_name, crop)
            write_empty_label(out_labels / f"hardneg_{image_path.stem}_{crop_count:02d}.txt")
            crop_count += 1
            added += 1

    return added


def write_dataset_yaml(output_root: Path):
    yaml_text = "\n".join(
        [
            f"path: {output_root.as_posix()}",
            "train: train/images",
            "val: valid/images",
            "test: test/images",
            "names:",
            "  0: drone",
            "",
        ]
    )
    (output_root / "data.yaml").write_text(yaml_text, encoding="utf-8")


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    source_root = args.source.resolve()
    background_root = args.background_dir.resolve()
    extra_negative_roots = [path.resolve() for path in args.extra_negative_dir]
    output_root = args.output.resolve()

    if output_root.exists():
        shutil.rmtree(output_root)

    split_aliases = {"train": "train", "valid": "val", "test": "test"}
    stats = {}
    for split, split_alias in split_aliases.items():
        copied = copy_source_split(source_root, output_root, split)
        background_added = add_background_images(
            background_root=background_root,
            output_root=output_root,
            split=split,
            split_alias=split_alias,
            crops_per_image=args.background_crops_per_image,
            min_crop_size=args.min_crop_size,
        )
        extra_negative_added = add_extra_negative_images(
            extra_roots=extra_negative_roots,
            output_root=output_root,
            split=split,
            crops_per_image=max(1, args.background_crops_per_image // 2),
            min_crop_size=args.min_crop_size,
        )
        per_image = args.train_hard_negatives_per_image if split == "train" else args.eval_hard_negatives_per_image
        hardneg_added = add_hard_negative_crops(
            source_root=source_root,
            output_root=output_root,
            split=split,
            per_image=per_image,
            min_crop_size=args.min_crop_size,
            seed=rng.randint(0, 10_000_000),
        )
        stats[split] = {
            "copied_positive_images": copied,
            "background_negatives_added": background_added,
            "extra_air_negatives_added": extra_negative_added,
            "hard_negatives_added": hardneg_added,
        }

    write_dataset_yaml(output_root)
    summary_lines = ["Robust YOLO dataset prepared:"]
    for split, values in stats.items():
        summary_lines.append(
            f"- {split}: positives={values['copied_positive_images']}, "
            f"background_negatives={values['background_negatives_added']}, "
            f"extra_air_negatives={values['extra_air_negatives_added']}, "
            f"hard_negatives={values['hard_negatives_added']}"
        )
    summary_lines.append(f"- config: {(output_root / 'data.yaml').resolve()}")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
