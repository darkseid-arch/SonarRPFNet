"""COCO instance annotations, deterministic augmentation and split validation."""
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

CLASSES = ["aircraft", "human_body", "ship", "car", "mine"]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate_coco(data):
    for key in ("images", "annotations", "categories"):
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"Missing COCO list: {key}")
        ids = [row["id"] for row in data[key]]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate IDs in {key}")
    images = {x["id"] for x in data["images"]}
    categories = {x["id"] for x in data["categories"]}
    if not categories:
        raise ValueError("At least one category is required")
    for ann in data["annotations"]:
        if ann["image_id"] not in images or ann["category_id"] not in categories:
            raise ValueError("Annotation references an unknown image or category")
        if not ann.get("segmentation"):
            raise ValueError("Instance segmentation annotations must contain masks")


class CocoInstances(Dataset):
    def __init__(self, images, annotations, size=128, augment=False, repeat=1):
        from pycocotools.coco import COCO
        self.root = Path(images).resolve()
        self.annotation_path = Path(annotations).resolve()
        data = load_json(annotations)
        validate_coco(data)
        if size < 32 or repeat < 1:
            raise ValueError("size >= 32 and repeat >= 1 are required")
        self.coco = COCO(str(annotations))
        self.ids = sorted(self.coco.imgs)
        if not self.ids:
            raise ValueError("The annotation split contains no images")
        self.categories = sorted(data["categories"], key=lambda x: x["id"])
        self.category_ids = [x["id"] for x in self.categories]
        self.names = [x["name"] for x in self.categories]
        self.mapping = {value: index for index, value in enumerate(self.category_ids)}
        self.size, self.augment, self.repeat = size, augment, repeat
        self.paths = []
        self.groups = set()
        for index in self.ids:
            row = self.coco.imgs[index]
            path = (self.root / row["file_name"]).resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                raise ValueError(f"Image missing or outside the image root: {row['file_name']}")
            self.paths.append(path)
            if "group" in row:
                self.groups.add(str(row["group"]))
        if len(self.paths) != len(set(self.paths)):
            raise ValueError("An image file occurs more than once in this split")

    def __len__(self):
        return len(self.ids) * self.repeat

    def __getitem__(self, index):
        if index < -len(self) or index >= len(self):
            raise IndexError(index)
        index %= len(self.ids)
        image_id = self.ids[index]
        row = self.coco.imgs[image_id]
        with Image.open(self.paths[index]) as stream:
            image = stream.convert("RGB")
        if image.size != (row["width"], row["height"]):
            raise ValueError(f"Image dimensions disagree with COCO metadata: {self.paths[index]}")
        original_size = image.size[::-1]
        image = np.array(image.resize((self.size, self.size), Image.Resampling.BILINEAR))
        masks, labels = [], []
        ignore = np.zeros((self.size, self.size), bool)
        for ann in self.coco.loadAnns(self.coco.getAnnIds(imgIds=[image_id])):
            binary = self.coco.annToMask(ann)
            binary = np.array(Image.fromarray(binary).resize((self.size, self.size), Image.Resampling.NEAREST), dtype=bool)
            if ann.get("iscrowd", 0):
                ignore |= binary
            elif binary.any():
                masks.append(binary)
                labels.append(self.mapping[ann["category_id"]])
        masks = np.stack(masks) if masks else np.zeros((0, self.size, self.size), bool)
        if self.augment:
            turns = random.randrange(4)
            image = np.rot90(image, turns, axes=(0, 1))
            masks = np.rot90(masks, turns, axes=(1, 2))
            ignore = np.rot90(ignore, turns)
            if random.random() < .5:
                image, masks, ignore = image[:, ::-1], masks[:, :, ::-1], ignore[:, ::-1]
        target = {"masks": torch.from_numpy(masks.copy()), "labels": torch.tensor(labels, dtype=torch.long),
                  "ignore": torch.from_numpy(ignore.copy()), "image_id": image_id,
                  "original_size": original_size}
        return torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255, target


def validate_disjoint(training, validation):
    if training.category_ids != validation.category_ids or training.names != validation.names:
        raise ValueError("Training/validation category mappings differ")
    if set(training.paths) & set(validation.paths):
        raise ValueError("Training and validation splits share image files")
    if training.groups & validation.groups:
        raise ValueError("Training and validation splits share source groups")


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)
