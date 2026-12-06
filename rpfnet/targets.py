"""Dense center sampling and farthest-contour polar training targets."""
import numpy as np
import torch

from .geometry import boundary_pixels, encode_polar


def assign_targets(points, strides, levels, target, center_radius=1.5):
    device = points.device
    xy = points.detach().cpu().numpy()
    stride = strides.detach().cpu().numpy()
    level = levels.detach().cpu().numpy()
    masks = target["masks"].cpu().numpy().astype(bool)
    labels = target["labels"].cpu().numpy()
    height, width = masks.shape[-2:]
    count = len(xy)
    owners = np.full(count, -1, np.int64)
    classes = np.full(count, -1, np.int64)  # -1 = background; -2 = ignore
    valid = (xy[:, 0] < width) & (xy[:, 1] < height)
    classes[~valid] = -2
    px = xy[:, 0].astype(int).clip(0, width - 1)
    py = xy[:, 1].astype(int).clip(0, height - 1)
    ignore = target.get("ignore")
    if ignore is not None:
        classes[ignore.cpu().numpy()[py, px]] = -2
    distances = np.full((count, 36), 1e-6, np.float32)
    angles = np.zeros_like(distances)
    centers = np.zeros(count, np.float32)
    area = np.full(count, np.inf)
    # Explicit FCOS-style scale ranges; these assignment details are not given in the paper.
    lower = np.array([0, 64, 128, 256, 512], np.float32)[level]
    upper = np.array([64, 128, 256, 512, np.inf], np.float32)[level]
    for instance, mask in enumerate(masks):
        yy, xx = np.nonzero(mask)
        if not len(xx):
            continue
        center = np.array([xx.mean() + .5, yy.mean() + .5])
        size = max(xx.max() - xx.min() + 1, yy.max() - yy.min() + 1)
        selected = (valid & mask[py, px] & (np.abs(xy - center).max(1) <= center_radius * stride)
                    & (size > lower) & (size <= upper) & (len(xx) < area))
        indices = np.flatnonzero(selected)
        if not len(indices):
            continue
        d, a = encode_polar(boundary_pixels(mask), xy[indices])
        owners[indices], classes[indices] = instance, labels[instance]
        area[indices], distances[indices], angles[indices] = len(xx), d, a
        centers[indices] = np.sqrt(d.min(1) / np.maximum(d.max(1), 1e-6))
    return {"labels": torch.as_tensor(classes, device=device), "owners": torch.as_tensor(owners, device=device),
            "distances": torch.as_tensor(distances, device=device), "angles": torch.as_tensor(angles, device=device),
            "centerness": torch.as_tensor(centers, device=device)}
