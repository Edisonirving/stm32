import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare a drone classification dataset.")
    parser.add_argument("--source", type=Path, required=True, help="Source folder with class subfolders.")
    parser.add_argument("--output", type=Path, required=True, help="Output dataset folder.")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--class-config",
        type=Path,
        help="Optional JSON config with 'classes' and optional 'class_map' to remap source folders.",
    )
    parser.add_argument(
        "--allow-missing-classes",
        action="store_true",
        help="Allow expected classes from config to have zero images. Useful for scaffolding only.",
    )
    return parser.parse_args()


def list_images(folder: Path):
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()])


def ensure_empty_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_split(files, dst_root: Path, split: str, class_name: str):
    target = dst_root / split / class_name
    target.mkdir(parents=True, exist_ok=True)
    for src in files:
        shutil.copy2(src, target / src.name)


def load_class_config(path: Path | None):
    if path is None:
        return None, None

    config = json.loads(path.read_text(encoding="utf-8"))
    classes = config.get("classes")
    class_map = config.get("class_map", {})

    if not classes or not isinstance(classes, list):
        raise ValueError("class_config must contain a non-empty 'classes' list.")
    if not isinstance(class_map, dict):
        raise ValueError("class_config 'class_map' must be a JSON object.")

    return classes, class_map


def main():
    args = parse_args()
    random.seed(args.seed)

    source = args.source.resolve()
    output = args.output.resolve()

    if not source.exists():
        raise FileNotFoundError(f"Source directory not found: {source}")

    if not (0 < args.train_ratio < 1 and 0 < args.val_ratio < 1 and args.train_ratio + args.val_ratio < 1):
        raise ValueError("Ratios must be between 0 and 1, and train_ratio + val_ratio must be < 1.")

    expected_classes, class_map = load_class_config(args.class_config.resolve() if args.class_config else None)

    ensure_empty_dir(output)

    source_classes = [d.name for d in source.iterdir() if d.is_dir()]
    if len(source_classes) < 2:
        raise ValueError("At least two class folders are required.")

    target_to_files = defaultdict(list)
    used_mapping = {}

    for source_class in source_classes:
        class_dir = source / source_class
        files = list_images(class_dir)
        if not files:
            raise ValueError(f"No images found in class folder: {class_dir}")

        target_class = class_map.get(source_class, source_class)
        target_to_files[target_class].extend(files)
        used_mapping[source_class] = target_class

    classes = expected_classes if expected_classes else sorted(target_to_files.keys())
    missing_classes = [class_name for class_name in classes if not target_to_files.get(class_name)]

    if missing_classes and not args.allow_missing_classes:
        raise ValueError(
            "Some configured classes have no images: "
            f"{missing_classes}. Add data first, or rerun with --allow-missing-classes for scaffolding."
        )

    metadata = {
        "source": str(source),
        "source_classes": source_classes,
        "classes": classes,
        "class_map": used_mapping,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
        "seed": args.seed,
        "missing_classes": missing_classes,
        "counts": {}
    }

    for class_name in classes:
        files = list(target_to_files.get(class_name, []))
        if not files:
            metadata["counts"][class_name] = {
                "total": 0,
                "train": 0,
                "val": 0,
                "test": 0
            }
            continue

        random.shuffle(files)

        total = len(files)
        train_end = int(total * args.train_ratio)
        val_end = train_end + int(total * args.val_ratio)

        train_files = files[:train_end]
        val_files = files[train_end:val_end]
        test_files = files[val_end:]

        copy_split(train_files, output, "train", class_name)
        copy_split(val_files, output, "val", class_name)
        copy_split(test_files, output, "test", class_name)

        metadata["counts"][class_name] = {
            "total": total,
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files)
        }

    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Dataset prepared at: {output}")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
