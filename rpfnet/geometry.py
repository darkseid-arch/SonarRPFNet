"""Polar encoding uses x = cx + r*sin(theta), y = cy + r*cos(theta)."""
import math
import numpy as np
from PIL import Image, ImageDraw
import torch

BASE_ANGLES = np.arange(5., 360., 10., dtype=np.float32)


def boundary_pixels(mask):
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, 1)
    erosion = np.ones_like(mask)
    for dy in range(3):
        for dx in range(3):
            erosion &= padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    yy, xx = np.nonzero(mask & ~erosion)
    return np.stack((xx + .5, yy + .5), axis=1).astype(np.float32)


def encode_polar(boundary, centers):
    """Farthest boundary sample within each 10-degree bin; absent bins get 1e-6/0."""
    boundary, centers = np.asarray(boundary), np.asarray(centers)
    distances = np.full((len(centers), 36), 1e-6, np.float32)
    offsets = np.zeros_like(distances)
    if not len(boundary):
        return distances, offsets
    for i, center in enumerate(centers):
        delta = boundary - center
        radius = np.sqrt(np.square(delta).sum(1))
        theta = np.degrees(np.arctan2(delta[:, 0], delta[:, 1])) % 360
        bins = np.minimum((theta / 10).astype(int), 35)
        for k in range(36):
            valid = np.flatnonzero(bins == k)
            if len(valid):
                j = valid[np.argmax(radius[valid])]
                distances[i, k] = max(radius[j], 1e-6)
                offsets[i, k] = np.clip(theta[j] - BASE_ANGLES[k], -4.999999, 4.999999)
    return distances, offsets


def polar_to_polygon(centers, distances, offsets):
    base = torch.arange(5, 360, 10, device=distances.device, dtype=distances.dtype)
    theta = (base + offsets) * math.pi / 180
    return centers[:, None, :] + torch.stack((distances * theta.sin(), distances * theta.cos()), dim=-1)


def polygon_mask(polygon, size):
    height, width = size
    canvas = Image.new("1", (width, height))
    if len(polygon) >= 3:
        ImageDraw.Draw(canvas).polygon([tuple(map(float, p)) for p in polygon], fill=1)
    return np.array(canvas, dtype=bool)


def polygon_box(polygon, size, padding=4):
    height, width = size
    x0, y0 = np.floor(np.min(polygon, axis=0) - padding).astype(int)
    x1, y1 = np.ceil(np.max(polygon, axis=0) + padding + 1).astype(int)
    return (int(np.clip(x0, 0, width - 1)), int(np.clip(y0, 0, height - 1)),
            int(np.clip(x1, 1, width)), int(np.clip(y1, 1, height)))


def flatten_predictions(output):
    flat = {}
    for key in ("classification", "centerness", "distances", "angles"):
        flat[key] = torch.cat([x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, x.shape[1])
                               for x in output[key]], dim=1)
    points, strides, levels = [], [], []
    for i, feature in enumerate(output["classification"]):
        h, w = feature.shape[-2:]
        stride = 8 * 2 ** i
        yy, xx = torch.meshgrid(torch.arange(h, device=feature.device), torch.arange(w, device=feature.device), indexing="ij")
        points.append(torch.stack((xx + .5, yy + .5), dim=-1).reshape(-1, 2) * stride)
        strides.append(torch.full((h*w,), stride, device=feature.device))
        levels.append(torch.full((h*w,), i, device=feature.device, dtype=torch.long))
    flat.update(points=torch.cat(points), strides=torch.cat(strides), levels=torch.cat(levels))
    return flat


def mask_nms(masks, scores, labels, threshold=.5, max_detections=100):
    order = np.argsort(-np.asarray(scores), kind="stable")
    keep = []
    for index in order:
        suppressed = False
        for previous in keep:
            if labels[index] != labels[previous]:
                continue
            union = np.logical_or(masks[index], masks[previous]).sum()
            iou = np.logical_and(masks[index], masks[previous]).sum() / max(union, 1)
            if iou > threshold:
                suppressed = True
                break
        if not suppressed:
            keep.append(int(index))
            if len(keep) == max_detections:
                break
    return keep
