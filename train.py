import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import ImageFile
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args():
    parser = argparse.ArgumentParser(description="Train a lightweight drone classifier.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset root with train/val/test subfolders.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights if available.")
    parser.add_argument(
        "--class-config",
        type=Path,
        help="Optional JSON config with a fixed 'classes' list to enforce label order.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(image_size: int):
    train_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tfms, eval_tfms


class FolderClassificationDataset(Dataset):
    def __init__(self, split_dir: Path, classes: list[str], transform=None):
        self.split_dir = split_dir
        self.classes = classes
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(classes)}
        self.transform = transform
        self.samples = []
        self.targets = []

        for class_name in classes:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                continue
            for image_path in sorted([p for p in class_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"} and p.is_file()]):
                label = self.class_to_idx[class_name]
                self.samples.append((image_path, label))
                self.targets.append(label)

        extra_dirs = sorted([p.name for p in split_dir.iterdir() if p.is_dir() and p.name not in self.class_to_idx])
        if extra_dirs:
            raise ValueError(f"Unknown class folders found in {split_dir}: {extra_dirs}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def load_expected_classes(class_config: Path | None):
    if class_config is None:
        return None
    config = json.loads(class_config.read_text(encoding="utf-8"))
    classes = config.get("classes")
    if not classes or not isinstance(classes, list):
        raise ValueError("class_config must contain a non-empty 'classes' list.")
    return classes


def infer_classes_from_train_dir(train_dir: Path):
    classes = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
    if not classes:
        raise ValueError(f"No class folders found in training directory: {train_dir}")
    return classes


def build_loaders(data_dir: Path, image_size: int, batch_size: int, workers: int, classes: list[str] | None):
    train_tfms, eval_tfms = build_transforms(image_size)

    resolved_classes = classes if classes else infer_classes_from_train_dir(data_dir / "train")
    train_ds = FolderClassificationDataset(data_dir / "train", resolved_classes, transform=train_tfms)
    val_ds = FolderClassificationDataset(data_dir / "val", resolved_classes, transform=eval_tfms)
    test_ds = FolderClassificationDataset(data_dir / "test", resolved_classes, transform=eval_tfms)

    if len(train_ds) == 0:
        raise ValueError("Training set is empty.")

    class_counts = np.bincount(train_ds.targets, minlength=len(train_ds.classes))
    sample_weights = [1.0 / class_counts[label] for label in train_ds.targets]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    return train_ds, val_ds, test_ds, train_loader, val_loader, test_loader, class_counts.tolist()


def create_model(num_classes: int, pretrained: bool):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    try:
        model = models.mobilenet_v3_small(weights=weights)
    except Exception as exc:
        if pretrained:
            print(f"Pretrained weights unavailable, falling back to random init: {exc}")
        model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += images.size(0)

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate_confusion(model, loader, device, num_classes: int):
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        preds = model(images).argmax(dim=1)
        for y_true, y_pred in zip(labels.cpu(), preds.cpu()):
            matrix[int(y_true), int(y_pred)] += 1
    return matrix.tolist()


def main():
    args = parse_args()
    set_seed(args.seed)

    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    expected_classes = load_expected_classes(args.class_config.resolve() if args.class_config else None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_ds, test_ds, train_loader, val_loader, test_loader, class_counts = build_loaders(
        data_dir, args.image_size, args.batch_size, args.workers, expected_classes
    )

    num_classes = len(train_ds.classes)
    model = create_model(num_classes, args.pretrained).to(device)
    class_weights = torch.tensor(
        [len(train_ds) / (num_classes * max(count, 1)) for count in class_counts],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_val_acc = 0.0
    metrics = {
        "classes": train_ds.classes,
        "device": str(device),
        "epochs": [],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "train_class_counts": dict(zip(train_ds.classes, class_counts)),
    }

    print(f"Training on device: {device}")
    print(f"Classes: {train_ds.classes}")
    print(f"Train/Val/Test: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")
    print(f"Train class counts: {dict(zip(train_ds.classes, class_counts))}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step(val_acc)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        metrics["epochs"].append(record)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": train_ds.classes,
                    "image_size": args.image_size,
                    "best_val_acc": best_val_acc,
                },
                output_dir / "best_model.pt",
            )

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
    confusion = evaluate_confusion(model, test_loader, device, num_classes)

    metrics["best_val_acc"] = best_val_acc
    metrics["test_loss"] = test_loss
    metrics["test_acc"] = test_acc
    metrics["confusion_matrix"] = confusion
    metrics["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    (output_dir / "labels.json").write_text(
        json.dumps({"classes": train_ds.classes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "train_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Saved checkpoint to: {output_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
