from argparse import Namespace
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from rpfnet import ModelConfig
from rpfnet.checkpoint import load_model
from rpfnet.synthetic import write_coco_scenes
from prepare_data import split
import run


def invoke(*args):
    root = Path(__file__).resolve().parents[1]
    return subprocess.run([sys.executable, *map(str, args)], cwd=root, env=dict(os.environ, OMP_NUM_THREADS="2"),
                          capture_output=True, text=True, check=True)


def test_training_resume_matches_uninterrupted_and_cli_prediction_evaluation(tmp_path, monkeypatch):
    path = write_coco_scenes(tmp_path/"data", count=6, size=64)
    split(Namespace(annotations=path, output=tmp_path/"splits", groups=None, seed=42,
                    train_count=3, val_count=1, train_fraction=.64, val_fraction=.16))
    config = {"model": ModelConfig(num_classes=2, backbone="tiny", channels=16, pyramid_depth=2, head_depth=1).to_dict(),
              "loss": {}, "training": {"epochs": 2, "batch_size": 2, "size": 64, "repeat": 1,
                                          "lr": .001, "final_lr": .0001, "constant_epochs": 1, "seed": 42}}
    config_path = tmp_path/"config.json"
    config_path.write_text(json.dumps(config))
    args = Namespace(config=config_path, images=tmp_path/"data/images", train=tmp_path/"splits/train.json",
                     val=tmp_path/"splits/val.json", output=tmp_path/"baseline", resume=None,
                     epochs=None, batch_size=None, workers=0, device="cpu")
    run.train(args)
    baseline = torch.load(tmp_path/"baseline/last.pt", map_location="cpu", weights_only=True)
    original_save = run.atomic_save

    def interrupt_after_first_epoch(value, path):
        original_save(value, path)
        if value["epoch"] == 0:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(run, "atomic_save", interrupt_after_first_epoch)
    args.output = tmp_path/"resumed"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run.train(args)
    monkeypatch.setattr(run, "atomic_save", original_save)
    args.resume = tmp_path/"resumed/last.pt"
    run.train(args)
    resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
    assert resumed["epoch"] == 1
    for key in baseline["model"]:
        torch.testing.assert_close(baseline["model"][key], resumed["model"][key], rtol=0, atol=0, msg=key)
    # Loading an existing checkpoint must not request ImageNet weights.
    model, checkpoint = load_model(args.resume)
    assert not model.config.pretrained and checkpoint["classes"] == ["elongated_object", "compact_object"]
    invoke("run.py", "predict", "--checkpoint", args.resume, "--image", tmp_path/"data/images/scene_000.png",
           "--size", 64, "--output", tmp_path/"prediction")
    assert np.array(Image.open(tmp_path/"prediction/instance_ids.png")).shape == (64, 64)
    invoke("run.py", "evaluate", "--checkpoint", args.resume, "--images", tmp_path/"data/images",
           "--annotations", tmp_path/"splits/test.json", "--size", 64, "--output", tmp_path/"evaluation")
    metrics = json.loads((tmp_path/"evaluation/metrics.json").read_text())
    assert metrics["images"] == 2 and metrics["metrics"]["AP"] is not None


def test_demo_cli_exports_self_contained_report_and_valid_images(tmp_path):
    invoke("demo.py", "--steps", 2, "--size", 64, "--output", tmp_path)
    summary = json.loads((tmp_path/"summary.json").read_text())
    assert summary["training_steps"] == 2 and summary["mode"] == "synthetic"
    assert all(np.isfinite(x["total"]) for x in summary["losses"])
    for name in ["input.png", "ground_truth.png", "overlay.png", "preview.png", "instance_ids.png"]:
        with Image.open(tmp_path/name) as image:
            image.verify()
    html = (tmp_path/"index.html").read_text()
    assert "data:image/png;base64," in html and 'id="toggle"' in html and 'id="opacity"' in html
    assert "not real-sonar accuracy or paper-table results" in html
