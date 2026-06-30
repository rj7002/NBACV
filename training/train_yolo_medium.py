#!/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
"""Train YOLO11x-medium on the basketball player detection dataset (COCO format)."""
import json
import os
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

BASE = Path(__file__).parent
COCO_DIR = BASE / "NBA Shooting.v1i.coco"
YOLO_DIR = BASE / "yolo_dataset_shooting"


def coco_to_yolo(split: str, cat_id_to_idx: dict):
    ann_file = COCO_DIR / split / "_annotations.coco.json"
    img_out = YOLO_DIR / "images" / split
    lbl_out = YOLO_DIR / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    with open(ann_file) as f:
        data = json.load(f)

    img_map = {img["id"]: img for img in data["images"]}
    anns_by_img: dict[int, list] = {}
    for ann in data["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    for img_info in data["images"]:
        src = COCO_DIR / split / img_info["file_name"]
        dst = img_out / img_info["file_name"]
        if not dst.exists():
            shutil.copy(src, dst)

        W, H = img_info["width"], img_info["height"]
        lines = []
        for ann in anns_by_img.get(img_info["id"], []):
            cls = cat_id_to_idx[ann["category_id"]]
            x, y, w, h = ann["bbox"]
            cx = (x + w / 2) / W
            cy = (y + h / 2) / H
            nw = w / W
            nh = h / H
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        label_path = lbl_out / (Path(img_info["file_name"]).stem + ".txt")
        label_path.write_text("\n".join(lines))


if __name__ == "__main__":
    with open(COCO_DIR / "train" / "_annotations.coco.json") as f:
        meta = json.load(f)

    categories = sorted(meta["categories"], key=lambda c: c["id"])
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(categories)}
    class_names = [c["name"] for c in categories]

    print("Converting COCO → YOLO format...")
    for split in ("train", "valid", "test"):
        if (COCO_DIR / split).exists():
            coco_to_yolo(split, cat_id_to_idx)
    print("Conversion done.")

    dataset_yaml = YOLO_DIR / "dataset.yaml"
    yaml.dump(
        {
            "path": str(YOLO_DIR),
            "train": "images/train",
            "val": "images/valid",
            "test": "images/test",
            "nc": len(class_names),
            "names": class_names,
        },
        open(dataset_yaml, "w"),
        default_flow_style=False,
    )

    model = YOLO("yolo11m.pt")

    model.train(
        data=str(dataset_yaml),
        epochs=100,
        imgsz=640,
        batch=16,  # reduced from 32 — medium model is ~3x larger than nano
        patience=20,
        device="mps",
        project=str(BASE / "yolo_runs"),
        name="shooting_yolo11m",
        exist_ok=True,
        cos_lr=True,
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )
