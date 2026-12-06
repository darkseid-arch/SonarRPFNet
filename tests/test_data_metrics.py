import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rpfnet.data import CocoInstances, validate_disjoint, validate_coco
from rpfnet.inference import coco_records
from rpfnet.metrics import coco_evaluate
from rpfnet.synthetic import write_coco_scenes
from prepare_data import split, convert_labelme
from argparse import Namespace


def test_coco_rle_loader_and_standard_ap(tmp_path):
    path = write_coco_scenes(tmp_path, count=3, size=64)
    dataset = CocoInstances(tmp_path/"images", path, size=64)
    records = []
    for image, target in dataset:
        assert image.shape == (3, 64, 64) and target["masks"].shape == (2, 64, 64)
        instances = [{"mask": mask.numpy(), "label": int(label), "score": .99}
                     for mask, label in zip(target["masks"], target["labels"])]
        records.extend(coco_records(instances, target["image_id"], dataset.category_ids))
    result = coco_evaluate(dataset.coco, records)
    assert result["AP"] == pytest.approx(1.) and result["AP50"] == pytest.approx(1.)
    empty = coco_evaluate(dataset.coco, [])
    assert empty["AP"] == 0 and empty["AP_large"] is None


def test_splits_preserve_groups_and_reject_leakage(tmp_path):
    path = write_coco_scenes(tmp_path, count=6, size=64)
    split(Namespace(annotations=path, output=tmp_path/"splits", groups=None, seed=42,
                    train_count=3, val_count=1, train_fraction=.64, val_fraction=.16))
    training = CocoInstances(tmp_path/"images", tmp_path/"splits/train.json")
    validation = CocoInstances(tmp_path/"images", tmp_path/"splits/val.json")
    validate_disjoint(training, validation)
    with pytest.raises(ValueError, match="share image"):
        validate_disjoint(training, training)
    validation.groups = training.groups
    with pytest.raises(ValueError, match="share source"):
        validate_disjoint(training, validation)


def test_labelme_group_id_retains_one_instance_with_multiple_polygons(tmp_path):
    from PIL import Image
    Image.new("RGB", (32, 32)).save(tmp_path/"one.png")
    labels = tmp_path/"labels"
    labels.mkdir()
    shapes = [{"label": "ship", "group_id": 1, "points": [[2, 2], [12, 2], [12, 12], [2, 12]]},
              {"label": "ship", "group_id": 1, "points": [[16, 16], [24, 16], [24, 24], [16, 24]]}]
    (labels/"one.json").write_text(json.dumps({"imagePath": "one.png", "shapes": shapes}))
    path = tmp_path/"coco.json"
    convert_labelme(Namespace(labels=labels, images=tmp_path, output=path, classes="ship"))
    data = json.loads(path.read_text())
    assert len(data["annotations"]) == 1 and len(data["annotations"][0]["segmentation"]) == 2
    dataset = CocoInstances(tmp_path, path, size=32)
    assert dataset[0][1]["masks"].sum() == 164


def test_duplicate_annotation_ids_are_rejected():
    with pytest.raises(ValueError, match="Duplicate IDs"):
        validate_coco({"images": [], "categories": [], "annotations": [{"id": 1}, {"id": 1}]})
