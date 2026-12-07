"""Train, evaluate and predict with RPFNet. See README.md for complete commands."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from gpu_runtime import Precision, floats, require_device
from torch.utils.data import DataLoader

from rpfnet import ModelConfig, RPFNet
from rpfnet.checkpoint import atomic_save, load_model, random_state, restore_random_state, seed_everything
from rpfnet.data import CocoInstances, collate, load_json, validate_disjoint
from rpfnet.inference import coco_records, decode_instances, export_instances, restore_instances
from rpfnet.losses import LossConfig, RPFNetLoss
from rpfnet.metrics import coco_evaluate


def worker_seed(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def choose_device(name):
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return torch.device(name)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def lr_for_epoch(epoch, epochs, warmup, initial, final):
    if epoch < warmup:
        return initial
    steps = epochs - warmup
    progress = (epoch - warmup) / max(steps - 1, 1)
    return initial + min(1., progress) * (final - initial)


def train(args):
    config = load_json(args.config)
    model_config = ModelConfig(**config.get("model", {}))
    loss_config = LossConfig(**config.get("loss", {}))
    training = config.get("training", {})
    seed = training.get("seed", 42)
    seed_everything(seed)
    epochs = args.epochs if args.epochs is not None else training.get("epochs", 100)
    batch_size = args.batch_size if args.batch_size is not None else training.get("batch_size", 32)
    size = training.get("size", 128)
    if min(epochs, batch_size) < 1 or args.workers < 0:
        raise ValueError("Epochs/batch size must be positive; workers must be nonnegative")
    device = require_device(args.device)
    precision = Precision(device, getattr(args, "precision", "fp32"))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists() and not args.resume:
        raise FileExistsError("The run folder already contains last.pt; resume it or choose a new output folder")
    training_data = CocoInstances(args.images, args.train, size=size, augment=True, repeat=training.get("repeat", 8))
    validation_data = CocoInstances(args.images, args.val, size=size)
    validate_disjoint(training_data, validation_data)
    if len(training_data.names) != model_config.num_classes:
        raise ValueError("Model class count differs from the annotation categories")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(training_data, batch_size=batch_size, shuffle=True, num_workers=args.workers,
                              collate_fn=collate, generator=generator, worker_init_fn=worker_seed, pin_memory=device.type == "cuda")
    val_loader = DataLoader(validation_data, batch_size=batch_size, num_workers=args.workers,
                            collate_fn=collate, worker_init_fn=worker_seed, pin_memory=device.type == "cuda")
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    model = RPFNet(replace(model_config, pretrained=False) if resume else model_config).to(device)
    criterion = RPFNetLoss(loss_config)
    initial_lr = training.get("lr", 1e-4)
    final_lr = training.get("final_lr", 1e-6)
    warmup = training.get("constant_epochs", 20)
    if not 0 <= warmup <= epochs or min(initial_lr, final_lr) <= 0:
        raise ValueError("Invalid constant-epoch count or learning rate")
    optimizer = torch.optim.Adam(model.parameters(), lr=initial_lr, weight_decay=training.get("weight_decay", 0.))
    start, best = 0, float("inf")
    if resume:
        old_config = dict(resume["model_config"])
        old_config["pretrained"] = model_config.pretrained
        if old_config != model_config.to_dict() or resume["loss_config"] != loss_config.to_dict():
            raise ValueError("Resume model/loss settings differ from the saved checkpoint")
        if resume["category_ids"] != training_data.category_ids or resume["classes"] != training_data.names:
            raise ValueError("Resume category mapping differs from the annotations")
        if resume.get("training_signature") != {"images": str(Path(args.images).resolve()),
                                                "train": str(Path(args.train).resolve()), "val": str(Path(args.val).resolve()),
                                                "size": size, "repeat": training_data.repeat, "batch_size": batch_size,
                                                "epochs": epochs, "workers": args.workers, "training": training}:
            raise ValueError("Resume requires the same data paths, training schedule, batch size and workers")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        start, best = resume["epoch"] + 1, resume["best_validation_loss"]
        restore_random_state(resume["random_state"], generator)
        precision.restore(resume)
    signature = {"images": str(Path(args.images).resolve()), "train": str(Path(args.train).resolve()),
                 "val": str(Path(args.val).resolve()), "size": size, "repeat": training_data.repeat,
                 "batch_size": batch_size, "epochs": epochs, "workers": args.workers, "training": training}
    write_json(output / "config.json", {"model": model_config.to_dict(), "loss": loss_config.to_dict(),
                                        "training": training, "effective_epochs": epochs, "signature": signature,
                                        "classes": training_data.names, "category_ids": training_data.category_ids})
    for epoch in range(start, epochs):
        rate = lr_for_epoch(epoch, epochs, warmup, initial_lr, final_lr)
        for group in optimizer.param_groups:
            group["lr"] = rate
        record = {"epoch": epoch + 1, "lr": rate}
        for phase, loader in (("train", train_loader), ("val", val_loader)):
            model.train(phase == "train")
            totals, count = {}, 0
            for images, targets in loader:
                with torch.set_grad_enabled(phase == "train"):
                    with precision.autocast():
                        prediction = model(images.to(device))
                    losses = criterion(floats(prediction), targets)
                    if not torch.isfinite(losses["total"]):
                        raise FloatingPointError(f"Nonfinite loss in {phase}, epoch {epoch + 1}")
                    if phase == "train":
                        optimizer.zero_grad(set_to_none=True)
                        precision.backward_step(losses["total"], optimizer, model.parameters(), training.get("grad_clip", 10.))
                for name, value in losses.items():
                    if isinstance(value, torch.Tensor):
                        totals[name] = totals.get(name, 0.) + value.detach().item() * len(images)
                count += len(images)
            record[phase] = {name: value / count for name, value in totals.items()}
        improved = record["val"]["total"] < best
        best = min(best, record["val"]["total"])
        checkpoint = {"model": model.state_dict(), "model_config": model_config.to_dict(), "loss_config": loss_config.to_dict(),
                      "optimizer": optimizer.state_dict(), "epoch": epoch, "best_validation_loss": best,
                      "classes": training_data.names, "category_ids": training_data.category_ids,
                      "training_signature": signature, "random_state": random_state(generator), **precision.state()}
        atomic_save(checkpoint, output / "last.pt")
        if improved:
            atomic_save(checkpoint, output / "best.pt")
        with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)


@torch.no_grad()
def evaluate(args):
    device = choose_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    dataset = CocoInstances(args.images, args.annotations, size=args.size)
    if dataset.category_ids != checkpoint["category_ids"] or dataset.names != checkpoint["classes"]:
        raise ValueError("Checkpoint and evaluation category mappings differ")
    records = []
    for i in range(len(dataset)):
        image, target = dataset[i]
        instances = decode_instances(model(image[None].to(device)), args.score_threshold, args.nms_threshold,
                                     args.mask_threshold, max_detections=args.max_detections)[0]
        instances = restore_instances(instances, (args.size, args.size), target["original_size"])
        records.extend(coco_records(instances, target["image_id"], dataset.category_ids))
    output = Path(args.output)
    write_json(output / "predictions.json", records)
    result = coco_evaluate(dataset.coco, records, dataset.ids)
    write_json(output / "metrics.json", {"metrics": result, "images": len(dataset), "detections": len(records),
                                         "size": args.size, "score_threshold": args.score_threshold,
                                         "nms_threshold": args.nms_threshold, "mask_threshold": args.mask_threshold})
    print(json.dumps(result))


@torch.no_grad()
def predict(args):
    device = choose_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    with Image.open(args.image) as stream:
        image = stream.convert("RGB")
    resized = image.resize((args.size, args.size), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float()[None] / 255
    instances = decode_instances(model(tensor.to(device)), args.score_threshold, args.nms_threshold,
                                 args.mask_threshold, max_detections=args.max_detections)[0]
    instances = restore_instances(instances, (args.size, args.size), (image.height, image.width))
    export_instances(image, instances, checkpoint["classes"], args.output)
    print(f"Saved {len(instances)} instances to {Path(args.output).resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--config", default=str(Path(__file__).parent / "configs/paper.json"))
    train_parser.add_argument("--images", required=True)
    train_parser.add_argument("--train", required=True)
    train_parser.add_argument("--val", required=True)
    train_parser.add_argument("--output", default="runs/ssis")
    train_parser.add_argument("--resume")
    train_parser.add_argument("--epochs", type=int)
    train_parser.add_argument("--batch-size", type=int)
    train_parser.add_argument("--workers", type=int, default=0)
    train_parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    for name in ("evaluate", "predict"):
        sub = commands.add_parser(name)
        sub.add_argument("--checkpoint", required=True)
        sub.add_argument("--size", type=int, default=256)
        sub.add_argument("--score-threshold", type=float, default=.05)
        sub.add_argument("--nms-threshold", type=float, default=.5)
        sub.add_argument("--mask-threshold", type=float, default=.5)
        sub.add_argument("--max-detections", type=int, default=100)
        sub.add_argument("--output", default=f"outputs/{name}")
        if name == "evaluate":
            sub.add_argument("--images", required=True)
            sub.add_argument("--annotations", required=True)
        else:
            sub.add_argument("--image", required=True)
    for sub in commands.choices.values():
        sub.add_argument("--device", default="cpu")
        sub.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or getattr(args, "size", 32) < 32:
        parser.error("threads >= 1 and size >= 32 are required")
    torch.set_num_threads(args.threads)
    {"train": train, "evaluate": evaluate, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
