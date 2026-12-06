"""Standard COCO mask AP, including valid evaluation of an empty prediction set."""
import copy
import numpy as np


def coco_evaluate(ground_truth, records, image_ids=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if records:
        # Older COCO releases require info even for local annotation files.
        ground_truth.dataset.setdefault("info", {})
        detections = ground_truth.loadRes(records)
    else:
        detections = COCO()
        detections.dataset = {"images": copy.deepcopy(ground_truth.dataset["images"]),
                              "categories": copy.deepcopy(ground_truth.dataset["categories"]), "annotations": []}
        detections.createIndex()
    evaluator = COCOeval(ground_truth, detections, "segm")
    if image_ids is not None:
        evaluator.params.imgIds = list(image_ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
             "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large"]
    result = {key: float(value) for key, value in zip(names, evaluator.stats)}
    # COCO uses -1 when no GT belongs to an area range. Keep it as missing, not as zero AP.
    return {key: (value if np.isfinite(value) and value >= 0 else None) for key, value in result.items()}
