"""Convert LabelMe polygons to COCO, then split original images before augmentation."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

from rpfnet.data import CLASSES, load_json, validate_coco


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def convert_labelme(args):
    from pycocotools import mask as mask_utils
    names = args.classes.split(",")
    if len(set(names)) != len(names) or not all(names):
        raise ValueError("Class names must be nonempty and unique")
    categories = [{"id": i+1, "name": name} for i, name in enumerate(names)]
    mapping = {row["name"]: row["id"] for row in categories}
    result = {"info": {"description": "Side-scan sonar instance annotations"}, "images": [], "annotations": [], "categories": categories}
    paths = sorted(Path(args.labels).glob("*.json"))
    if not paths:
        raise ValueError("No LabelMe JSON files found")
    seen = set()
    for image_id, path in enumerate(paths, 1):
        source = load_json(path)
        filename = Path(source.get("imagePath", "")).name
        image_path = Path(args.images) / filename
        if not filename or filename in seen:
            raise ValueError("LabelMe imagePath must identify a unique image filename")
        seen.add(filename)
        with Image.open(image_path) as image:
            width, height = image.size
        result["images"].append({"id": image_id, "file_name": filename, "width": width, "height": height})
        groups = {}
        for shape_index, shape in enumerate(source["shapes"]):
            label = shape["label"]
            if label not in mapping:
                raise ValueError(f"Unknown category {label!r} in {path.name}")
            if shape.get("shape_type", "polygon") != "polygon":
                raise ValueError("Only polygon shapes are supported; convert other LabelMe shapes to polygons first")
            points = np.asarray(shape["points"], dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
                raise ValueError(f"Invalid polygon in {path.name}")
            points[:, 0] = points[:, 0].clip(0, width)
            points[:, 1] = points[:, 1].clip(0, height)
            group = shape.get("group_id")
            key = (label, ("group", str(group)) if group is not None else ("shape", shape_index))
            groups.setdefault(key, []).append(points.flatten().tolist())
        for (label, group), polygons in groups.items():
            rle = mask_utils.merge(mask_utils.frPyObjects(polygons, height, width))
            area = float(mask_utils.area(rle))
            if area <= 0:
                raise ValueError(f"Zero-area instance in {path.name}")
            result["annotations"].append({"id": len(result["annotations"])+1, "image_id": image_id,
                                          "category_id": mapping[label], "segmentation": polygons,
                                          "bbox": mask_utils.toBbox(rle).tolist(), "area": area, "iscrowd": 0})
    validate_coco(result)
    write(args.output, result)
    print(f"Converted {len(result['images'])} images and {len(result['annotations'])} instances")


def split(args):
    data = load_json(args.annotations)
    validate_coco(data)
    groups = load_json(args.groups) if args.groups else {}
    buckets = {}
    for row in data["images"]:
        group = str(groups.get(row["file_name"], row.get("group", row["file_name"])))
        row["group"] = group
        buckets.setdefault(group, []).append(row)
    if len(buckets) < 3:
        raise ValueError("At least three source groups are needed for disjoint train/val/test splits")
    keys = sorted(buckets)
    random.Random(args.seed).shuffle(keys)
    if args.train_count is not None or args.val_count is not None:
        if args.train_count is None or args.val_count is None:
            raise ValueError("Supply both --train-count and --val-count")
        if any(len(v) != 1 for v in buckets.values()):
            raise ValueError("Exact image counts require one image per group; use fractions for grouped images")
        ntrain, nval = args.train_count, args.val_count
    else:
        if args.train_fraction <= 0 or args.val_fraction <= 0 or args.train_fraction + args.val_fraction >= 1:
            raise ValueError("Train/val fractions must be positive and leave a nonempty test fraction")
        ntrain = max(1, int(len(keys) * args.train_fraction))
        nval = max(1, int(len(keys) * args.val_fraction))
    if min(ntrain, nval) < 1 or ntrain + nval >= len(keys):
        raise ValueError("Split settings must leave nonempty train, val and test sets")
    selected = {"train": keys[:ntrain], "val": keys[ntrain:ntrain+nval], "test": keys[ntrain+nval:]}
    for name, group_keys in selected.items():
        rows = [row for key in group_keys for row in buckets[key]]
        ids = {row["id"] for row in rows}
        subset = {**data, "images": rows, "annotations": [x for x in data["annotations"] if x["image_id"] in ids]}
        write(Path(args.output) / f"{name}.json", subset)
        print(f"{name}: {len(rows)} original images, {len(group_keys)} source groups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    convert = sub.add_parser("labelme")
    convert.add_argument("--labels", required=True)
    convert.add_argument("--images", required=True)
    convert.add_argument("--output", required=True)
    convert.add_argument("--classes", default=",".join(CLASSES))
    splitting = sub.add_parser("split")
    splitting.add_argument("--annotations", required=True)
    splitting.add_argument("--output", required=True)
    splitting.add_argument("--groups")
    splitting.add_argument("--seed", type=int, default=42)
    splitting.add_argument("--train-fraction", type=float, default=.64)
    splitting.add_argument("--val-fraction", type=float, default=.16)
    splitting.add_argument("--train-count", type=int)
    splitting.add_argument("--val-count", type=int)
    demo = sub.add_parser("demo")
    demo.add_argument("--output", default="data/demo")
    demo.add_argument("--count", type=int, default=8)
    demo.add_argument("--size", type=int, default=96)
    args = parser.parse_args()
    if args.command == "demo":
        if args.count < 3 or args.size < 64:
            parser.error("Demo data require count >= 3 and size >= 64")
        from rpfnet.synthetic import write_coco_scenes
        annotations = write_coco_scenes(args.output, args.count, args.size)
        split(argparse.Namespace(annotations=annotations, output=Path(args.output)/"splits", groups=None,
                                 seed=42, train_count=None, val_count=None, train_fraction=.64, val_fraction=.16))
    else:
        (convert_labelme if args.command == "labelme" else split)(args)


if __name__ == "__main__":
    main()
