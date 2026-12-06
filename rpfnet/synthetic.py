"""Procedural sonar-like scenes for software demonstrations, not benchmark data."""
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
import torch

DEMO_CLASSES = ["elongated_object", "compact_object"]


def make_scene(seed, size=96):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    base = 45 + 10 * np.sin(xx / 9) + rng.normal(0, 6, (size, size))
    shapes = []
    for label, (cx, cy, rx, ry) in enumerate(((.30, .35, .18, .075), (.70, .67, .10, .13))):
        cx, cy = np.array([cx, cy]) * size + rng.integers(-2, 3, 2)
        rx, ry = rx * size, ry * size
        theta = np.linspace(0, 2*np.pi, 60, endpoint=False)
        if label == 0:
            polygon = np.array([[cx-rx, cy], [cx-rx*.6, cy-ry], [cx+rx*.6, cy-ry],
                                [cx+rx, cy], [cx+rx*.6, cy+ry], [cx-rx*.6, cy+ry]])
        else:
            polygon = np.stack((cx + rx*np.cos(theta), cy + ry*np.sin(theta)), axis=1)
        canvas = Image.new("1", (size, size))
        ImageDraw.Draw(canvas).polygon([tuple(p) for p in polygon], fill=1)
        mask = np.array(canvas, dtype=bool)
        shadow = np.roll(mask, int(.07*size), axis=1)
        base[shadow & ~mask] *= .35
        base[mask] += 95 + rng.normal(0, 8, mask.sum())
        shapes.append(mask)
    gray = (base * (1 + rng.normal(0, .12, base.shape))).clip(0, 255)
    rgb = np.stack((gray * 1.18, gray*.93, gray*.50), axis=-1).clip(0, 255).astype(np.uint8)
    target = {"masks": torch.from_numpy(np.stack(shapes)), "labels": torch.tensor([0, 1]),
              "ignore": torch.zeros(size, size, dtype=torch.bool), "original_size": (size, size), "image_id": seed}
    image = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
    return image, target


def write_coco_scenes(output, count=8, size=96):
    from pycocotools import mask as mask_utils
    root = Path(output)
    (root / "images").mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    for i in range(count):
        image, target = make_scene(i + 100, size)
        name = f"scene_{i:03d}.png"
        Image.fromarray((image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(root / "images" / name)
        images.append({"id": i+1, "file_name": name, "width": size, "height": size, "group": f"scene_{i:03d}"})
        for label, mask in zip(target["labels"], target["masks"]):
            rle = mask_utils.encode(np.asfortranarray(mask.numpy(), dtype=np.uint8))
            rle["counts"] = rle["counts"].decode("ascii")
            annotations.append({"id": len(annotations)+1, "image_id": i+1, "category_id": int(label)+1,
                                "segmentation": rle, "area": float(mask_utils.area(rle)),
                                "bbox": mask_utils.toBbox(rle).tolist(), "iscrowd": 0})
    data = {"info": {"description": "Procedural software-test scenes, not SSIS"}, "images": images,
            "annotations": annotations, "categories": [{"id": i+1, "name": name} for i, name in enumerate(DEMO_CLASSES)]}
    (root / "annotations.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return root / "annotations.json"
