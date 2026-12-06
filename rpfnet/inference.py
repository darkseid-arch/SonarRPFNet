"""Decode polar contours, apply semantic clipping, and suppress duplicate masks."""
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
import torch

from .geometry import flatten_predictions, mask_nms, polar_to_polygon, polygon_box, polygon_mask

COLORS = [(51, 166, 255), (255, 166, 61), (72, 214, 159), (221, 110, 228), (255, 103, 116)]


@torch.no_grad()
def decode_instances(output, score_threshold=.05, nms_threshold=.5, mask_threshold=.5,
                     pre_nms_topk=300, max_detections=100, semantic=True, crop_padding=4):
    if not (0 <= score_threshold <= 1 and 0 <= nms_threshold <= 1 and 0 <= mask_threshold <= 1):
        raise ValueError("Thresholds must be between zero and one")
    if min(pre_nms_topk, max_detections) < 1:
        raise ValueError("Candidate limits must be positive")
    flat = flatten_predictions(output)
    height, width = output["image_size"]
    valid_points = (flat["points"][:, 0] < width) & (flat["points"][:, 1] < height)
    results = []
    for batch in range(output["semantic"].shape[0]):
        scores = flat["classification"][batch].sigmoid() * flat["centerness"][batch].sigmoid()
        scores[~valid_points] = -1
        values, indices = scores.flatten().topk(min(pre_nms_topk, scores.numel()))
        indices = indices[values >= score_threshold]
        values = values[values >= score_threshold]
        point_ids = indices // scores.shape[1]
        labels = (indices % scores.shape[1]).cpu().numpy()
        polygons = polar_to_polygon(flat["points"][point_ids], flat["distances"][batch, point_ids],
                                    flat["angles"][batch, point_ids]).cpu().numpy()
        polygons[..., 0] = polygons[..., 0].clip(0, width - 1)
        polygons[..., 1] = polygons[..., 1].clip(0, height - 1)
        probabilities = output["semantic"][batch].sigmoid().cpu().numpy()
        candidates = []
        for polygon, label, score, point_index in zip(polygons, labels, values.cpu().tolist(), point_ids.cpu().tolist()):
            binary = polygon_mask(polygon, (height, width))
            if semantic:
                x0, y0, x1, y1 = polygon_box(polygon, (height, width), crop_padding)
                region = np.zeros_like(binary)
                region[y0:y1, x0:x1] = probabilities[int(label), y0:y1, x0:x1] >= mask_threshold
                binary &= region
            if not binary.any():
                continue
            yy, xx = np.nonzero(binary)
            candidates.append({"label": int(label), "score": float(score), "mask": binary,
                               "polygon": polygon.tolist(), "box": [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)],
                               "point_index": point_index})
        keep = mask_nms([x["mask"] for x in candidates], [x["score"] for x in candidates],
                        [x["label"] for x in candidates], nms_threshold, max_detections)
        results.append([candidates[i] for i in keep])
    return results


def restore_instances(instances, network_size, original_size):
    """Restore coordinates/masks after the documented square input resize."""
    nh, nw = network_size
    oh, ow = original_size
    results = []
    for instance in instances:
        value = dict(instance)
        mask = np.array(Image.fromarray(instance["mask"]).resize((ow, oh), Image.Resampling.NEAREST), dtype=bool)
        if not mask.any():
            continue
        polygon = np.asarray(instance["polygon"], dtype=float) * np.array([ow / nw, oh / nh])
        yy, xx = np.nonzero(mask)
        value.update(mask=mask, polygon=polygon.tolist(), box=[int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)])
        results.append(value)
    return results


def render_overlay(image, instances, names, opacity=.55):
    image = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image, dtype=np.uint8)
    canvas = image.astype(float).copy()
    for i, instance in enumerate(instances):
        color = np.asarray(COLORS[i % len(COLORS)])
        canvas[instance["mask"]] = (1 - opacity) * canvas[instance["mask"]] + opacity * color
    result = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    for i, instance in enumerate(instances):
        color = COLORS[i % len(COLORS)]
        draw.rectangle(instance["box"], outline=color, width=1)
        x, y = instance["box"][:2]
        text = f"#{i+1} {instance['score']:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text)
        x = max(0, min(x, result.width - (right-left) - 1))
        y = max(0, y - (bottom-top) - 4)
        draw.text((x, y), text, fill=color)
    return result


def export_instances(image, instances, names, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB")
    rgb.save(output / "input.png")
    render_overlay(rgb, instances, names).save(output / "overlay.png")
    ids = np.zeros((rgb.height, rgb.width), dtype=np.uint16)
    records = []
    for i, instance in enumerate(instances, 1):
        ids[instance["mask"] & (ids == 0)] = i
        Image.fromarray(instance["mask"].astype(np.uint8) * 255).save(output / f"instance_{i:03d}.png")
        records.append({"instance_id": i, "label": instance["label"], "category": names[instance["label"]],
                        "score": instance["score"], "box_xyxy": instance["box"], "polygon": instance["polygon"]})
    Image.fromarray(ids).save(output / "instance_ids.png")
    (output / "instances.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def coco_records(instances, image_id, category_ids):
    from pycocotools import mask as mask_utils
    records = []
    for instance in instances:
        rle = mask_utils.encode(np.asfortranarray(instance["mask"], dtype=np.uint8))
        rle["counts"] = rle["counts"].decode("ascii")
        records.append({"image_id": int(image_id), "category_id": int(category_ids[instance["label"]]),
                        "score": instance["score"], "segmentation": rle})
    return records
