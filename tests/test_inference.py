import numpy as np
import torch

from rpfnet.geometry import mask_nms
from rpfnet.inference import decode_instances, restore_instances


def test_nms_is_class_aware():
    mask = np.ones((12, 12), bool)
    assert mask_nms([mask, mask, mask], [.9, .8, .7], [0, 0, 1]) == [0, 2]


def test_decoding_uses_product_of_class_and_centerness_and_semantic_mask():
    output = {"classification": [torch.tensor([[[[2.]]]])], "centerness": [torch.tensor([[[[1.]]]])],
              "distances": [torch.ones(1, 36, 1, 1)*3], "angles": [torch.zeros(1, 36, 1, 1)],
              "semantic": torch.ones(1, 1, 16, 16)*10, "image_size": (16, 16)}
    results = decode_instances(output)[0]
    assert len(results) == 1 and results[0]["mask"].any()
    assert abs(results[0]["score"] - (torch.sigmoid(torch.tensor(2.))*torch.sigmoid(torch.tensor(1.))).item()) < 1e-6
    output["semantic"].fill_(-10)
    assert decode_instances(output)[0] == []


def test_non_square_restore_uses_original_dimensions():
    mask = np.zeros((16, 16), bool)
    mask[3:7, 4:8] = True
    original = {"mask": mask, "polygon": [[4., 3.], [8., 7.]], "box": [4, 3, 8, 7], "label": 0, "score": .8}
    restored = restore_instances([original], (16, 16), (32, 48))[0]
    assert restored["mask"].shape == (32, 48)
    assert restored["polygon"] == [[12., 6.], [24., 14.]]
