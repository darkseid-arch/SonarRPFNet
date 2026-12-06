"""Five-term objective: focal, centerness, polar IoU, angular Smooth-L1 and C-ROI."""
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import flatten_predictions, polar_to_polygon, polygon_box
from .targets import assign_targets


@dataclass
class LossConfig:
    focal_alpha: float = .25
    focal_gamma: float = .2
    lambda_center: float = 1.
    lambda_mask: float = 1.
    lambda_angle: float = .2
    lambda_semantic: float = 1.
    center_radius: float = 1.5
    crop_padding: int = 4
    roi_source: str = "predicted"

    def __post_init__(self):
        if self.roi_source not in {"predicted", "ground_truth"}:
            raise ValueError("roi_source must be predicted or ground_truth")
        if self.center_radius <= 0 or self.crop_padding < 0:
            raise ValueError("Invalid center sampling radius or crop padding")
        if not 0 <= self.focal_alpha <= 1 or self.focal_gamma < 0:
            raise ValueError("Invalid focal-loss parameters")
        if min(self.lambda_center, self.lambda_mask, self.lambda_angle, self.lambda_semantic) < 0:
            raise ValueError("Loss weights must be nonnegative")

    def to_dict(self):
        return asdict(self)


def polar_iou_loss(prediction, target):
    maximum = torch.maximum(prediction, target).sum(-1)
    minimum = torch.minimum(prediction, target).sum(-1).clamp_min(1e-6)
    return (maximum / minimum).clamp_min(1).log()


def sigmoid_focal(logits, targets, alpha=.25, gamma=.2):
    probability = logits.sigmoid()
    pt = torch.where(targets.bool(), probability, 1 - probability)
    alpha_t = torch.where(targets.bool(), alpha, 1 - alpha)
    return alpha_t * (1 - pt).pow(gamma) * F.binary_cross_entropy_with_logits(logits, targets, reduction="none")


class RPFNetLoss(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or LossConfig()

    def forward(self, output, targets):
        flat = flatten_predictions(output)
        device = flat["points"].device
        terms = {key: output["semantic"].sum() * 0 for key in ("classification", "centerness", "polar", "angle", "semantic")}
        total_positive = 0
        for batch, target in enumerate(targets):
            assigned = assign_targets(flat["points"], flat["strides"], flat["levels"], target, self.config.center_radius)
            labels = assigned["labels"]
            positive = labels >= 0
            valid = labels != -2
            npositive = int(positive.sum())
            total_positive += npositive
            cls_target = torch.zeros_like(flat["classification"][batch])
            cls_target[positive, labels[positive]] = 1
            terms["classification"] = terms["classification"] + sigmoid_focal(
                flat["classification"][batch][valid], cls_target[valid], self.config.focal_alpha, self.config.focal_gamma).sum() / max(npositive, 1)
            if not npositive:
                # Retain differentiability of unused regression branches on empty images.
                for term, branch in (("centerness", "centerness"), ("polar", "distances"), ("angle", "angles")):
                    terms[term] = terms[term] + flat[branch][batch].sum() * 0
                continue
            center = assigned["centerness"][positive]
            terms["centerness"] = terms["centerness"] + F.binary_cross_entropy_with_logits(
                flat["centerness"][batch, positive, 0], center)
            terms["polar"] = terms["polar"] + (polar_iou_loss(flat["distances"][batch, positive], assigned["distances"][positive])
                                                               * center).sum() / center.sum().clamp_min(1e-6)
            terms["angle"] = terms["angle"] + F.smooth_l1_loss(
                flat["angles"][batch, positive], assigned["angles"][positive], reduction="none").sum(1).mean()
            # One representative positive per instance keeps C-ROI cost bounded.
            semantic_target = torch.zeros_like(output["semantic"][batch])
            for mask, label in zip(target["masks"], target["labels"]):
                semantic_target[int(label)] = torch.maximum(semantic_target[int(label)], mask.to(device).float())
            rois = []
            for owner in assigned["owners"][positive].unique():
                candidates = torch.where(assigned["owners"] == owner)[0]
                chosen = candidates[assigned["centerness"][candidates].argmax()]
                if self.config.roi_source == "predicted":
                    polygon = polar_to_polygon(flat["points"][chosen:chosen+1],
                                               flat["distances"][batch, chosen:chosen+1],
                                               flat["angles"][batch, chosen:chosen+1])[0].detach().cpu().numpy()
                else:
                    yy, xx = torch.where(target["masks"][int(owner)])
                    polygon = np.array([[xx.min(), yy.min()], [xx.max() + 1, yy.max() + 1]], dtype=float)
                x0, y0, x1, y1 = polygon_box(polygon, output["image_size"], self.config.crop_padding)
                loss = F.binary_cross_entropy_with_logits(output["semantic"][batch, :, y0:y1, x0:x1],
                                                          semantic_target[:, y0:y1, x0:x1], reduction="none")
                ignore = target.get("ignore")
                valid_roi = torch.ones_like(loss[:1], dtype=torch.bool) if ignore is None else ~ignore[y0:y1, x0:x1].to(device)[None]
                rois.append((loss * valid_roi).sum() / (valid_roi.sum() * loss.shape[0]).clamp_min(1))
            if rois:
                terms["semantic"] = terms["semantic"] + torch.stack(rois).mean()
        for key in terms:
            terms[key] = terms[key] / len(targets)
        terms["total"] = (terms["classification"] + self.config.lambda_center * terms["centerness"]
                          + self.config.lambda_mask * terms["polar"] + self.config.lambda_angle * terms["angle"]
                          + self.config.lambda_semantic * terms["semantic"])
        terms["positive_points"] = total_positive
        return terms
