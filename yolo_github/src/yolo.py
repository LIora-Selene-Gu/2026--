from ultralytics import YOLO
import os
import random
import shutil
from pathlib import Path
import math
import torch

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def clamp01(value):
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def polygon_area(coords):
    points = len(coords) // 2
    if points < 3:
        return 0.0
    area = 0.0
    for i in range(points):
        x1 = coords[2 * i]
        y1 = coords[2 * i + 1]
        j = (i + 1) % points
        x2 = coords[2 * j]
        y2 = coords[2 * j + 1]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def dedupe_points(coords):
    points = []
    for i in range(0, len(coords), 2):
        pt = (coords[i], coords[i + 1])
        if not points or pt != points[-1]:
            points.append(pt)
    if len(points) >= 2 and points[0] == points[-1]:
        points = points[:-1]
    flat = []
    for x, y in points:
        flat.append(x)
        flat.append(y)
    return flat


def line_to_polygon(tokens):
    if len(tokens) < 3:
        return None
    cls = tokens[0]
    try:
        coords = [float(x) for x in tokens[1:]]
    except ValueError:
        return None

    if len(coords) == 4:
        x, y, w, h = coords
        x1 = x - w / 2.0
        x2 = x + w / 2.0
        y1 = y - h / 2.0
        y2 = y + h / 2.0
        coords = [x1, y1, x2, y1, x2, y2, x1, y2]

    if len(coords) < 6 or len(coords) % 2 != 0:
        return None

    if not all(math.isfinite(c) for c in coords):
        return None

    coords = [clamp01(c) for c in coords]
    coords = dedupe_points(coords)

    if len(coords) < 6:
        return None

    if polygon_area(coords) < 1e-6:
        return None

    return cls, coords


def clean_label_file(src, dst):
    kept = []
    dropped = 0
    with src.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            tokens = line.split()
            item = line_to_polygon(tokens)
            if item is None:
                dropped += 1
                continue
            kept.append(item)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for cls, coords in kept:
            coord_text = " ".join(f"{c:.6f}" for c in coords)
            f.write(f"{cls} {coord_text}\n")

    return len(kept), dropped


def prepare_dataset(train_ratio=0.8, seed=42):
    raw_root = (ROOT / ".." / "resource").resolve()
    images_dir = raw_root / "images"
    labels_dir = raw_root / "labels"

    split_root = raw_root / "split_seg"
    if split_root.exists():
        shutil.rmtree(split_root)

    (split_root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (split_root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (split_root / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (split_root / "labels" / "val").mkdir(parents=True, exist_ok=True)

    images = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    images.sort(key=lambda p: p.name)
    rng = random.Random(seed)
    rng.shuffle(images)

    if len(images) > 1:
        split_index = max(1, min(len(images) - 1, int(len(images) * train_ratio)))
    else:
        split_index = len(images)
    train_images = images[:split_index]
    val_images = images[split_index:]

    total_kept = 0
    total_dropped = 0

    def process_split(items, split_name):
        nonlocal total_kept, total_dropped
        for img_path in items:
            dst_img = split_root / "images" / split_name / img_path.name
            shutil.copy2(img_path, dst_img)

            src_label = labels_dir / f"{img_path.stem}.txt"
            dst_label = split_root / "labels" / split_name / f"{img_path.stem}.txt"
            if src_label.exists():
                kept, dropped = clean_label_file(src_label, dst_label)
                total_kept += kept
                total_dropped += dropped
            else:
                dst_label.write_text("", encoding="utf-8")

    process_split(train_images, "train")
    process_split(val_images, "val")

    yaml_path = ROOT / "med_split.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {split_root.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: polyp",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"Split dataset created at: {split_root}")
    print(f"Train images: {len(train_images)} | Val images: {len(val_images)}")
    print(f"Kept segments: {total_kept} | Dropped invalid lines: {total_dropped}")

    return yaml_path


def pick_device():
    return 0 if torch.cuda.is_available() else "cpu"


def pick_batch(device):
    return 16 if device != "cpu" else 4


def pick_workers():
    count = os.cpu_count() or 4
    return max(2, min(8, count - 1))


if __name__ == "__main__":
    data_yaml = prepare_dataset(train_ratio=0.8, seed=42)

    device = pick_device()
    batch = pick_batch(device)
    workers = pick_workers()
    use_amp = device != "cpu"

    model = YOLO("yolov9c-seg.pt")
    model.train(
        data=str(data_yaml),
        epochs=240,
        imgsz=640,
        batch=batch,
        device=device,
        workers=workers,
        cache="ram",
        project="runs/segment",
        name="train_testImg_opt2",
        exist_ok=True,
        # Stability + generalization
        seed=42,
        deterministic=True,
        single_cls=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.1,
        weight_decay=0.0005,
        warmup_epochs=5.0,
        cos_lr=True,
        patience=60,
        close_mosaic=15,
        # Augmentations (mild but effective)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.8,
        mixup=0.1,
        copy_paste=0.2,
        amp=use_amp,
    )
