import argparse
import os
from pathlib import Path
from itertools import repeat

import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Train a lightweight YOLO drone detector.")
    parser.add_argument("--data", type=Path, default=Path("configs/drone_detection.yaml"))
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO checkpoint, e.g. yolo11n.pt or yolo8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", type=Path, default=Path("outputs/yolo_detect"))
    parser.add_argument("--name", type=str, default="drone_binary")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--cache", action="store_true")
    return parser.parse_args()


def resolve_split_path(dataset_root: Path, split_value):
    if not split_value:
        return None
    split_path = Path(split_value)
    if split_path.is_absolute():
        return split_path
    return (dataset_root / split_path).resolve()


def build_split_cache(images_dir: Path, names_count: int):
    from ultralytics.data.dataset import DATASET_CACHE_VERSION
    from ultralytics.data.utils import get_hash, img2label_paths, save_dataset_cache_file, verify_image_label

    if not images_dir.exists():
        return

    label_dir = images_dir.parent / "labels"
    cache_path = label_dir.with_suffix(".cache")
    image_files = sorted(str(path.resolve()) for path in images_dir.iterdir() if path.is_file())
    if not image_files:
        return

    label_files = img2label_paths(image_files)
    x = {"labels": []}
    nm = nf = ne = nc = 0
    msgs = []

    for result in map(
        verify_image_label,
        zip(
            image_files,
            label_files,
            repeat(""),
            repeat(False),
            repeat(names_count),
            repeat(0),
            repeat(0),
            repeat(False),
        ),
    ):
        im_file, lb, shape, segments, keypoint, nm_f, nf_f, ne_f, nc_f, msg = result
        nm += nm_f
        nf += nf_f
        ne += ne_f
        nc += nc_f
        if im_file:
            x["labels"].append(
                {
                    "im_file": im_file,
                    "shape": shape,
                    "cls": lb[:, 0:1],
                    "bboxes": lb[:, 1:],
                    "segments": segments,
                    "keypoints": keypoint,
                    "normalized": True,
                    "bbox_format": "xywh",
                }
            )
        if msg:
            msgs.append(msg)

    x["hash"] = get_hash(label_files + image_files)
    x["results"] = (nf, nm, ne, nc, len(image_files))
    x["msgs"] = msgs
    save_dataset_cache_file("", cache_path, x, DATASET_CACHE_VERSION)


def prepare_dataset_caches(data_config: Path):
    with data_config.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    dataset_root = Path(data.get("path", data_config.parent)).resolve()
    names = data.get("names", {})
    names_count = len(names)
    for split_key in ("train", "val", "test"):
        images_dir = resolve_split_path(dataset_root, data.get(split_key))
        if images_dir is not None:
            build_split_cache(images_dir=images_dir, names_count=names_count)


def main():
    args = parse_args()
    config_dir = Path(".ultralytics").resolve()
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)

    from ultralytics import YOLO

    project = args.project.resolve()
    project.mkdir(parents=True, exist_ok=True)
    prepare_dataset_caches(args.data.resolve())

    model = YOLO(args.model)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(project),
        name=args.name,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        cache=args.cache,
        pretrained=True,
    )


if __name__ == "__main__":
    main()
