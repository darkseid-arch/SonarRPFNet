import math

import numpy as np
import pytest
import torch

from rpfnet import ModelConfig, RPFNet
from rpfnet.geometry import BASE_ANGLES, encode_polar, flatten_predictions, polar_to_polygon
from rpfnet.losses import RPFNetLoss, polar_iou_loss
from rpfnet.model import FrequencyFusion
from rpfnet.synthetic import make_scene
from rpfnet.targets import assign_targets

torch.set_num_threads(2)


def test_polar_encoder_decoder_and_empty_bins():
    center = np.array([[32., 32.]], np.float32)
    angles = np.deg2rad(BASE_ANGLES + 2)
    contour = center + 10*np.stack((np.sin(angles), np.cos(angles)), axis=1)
    distances, offsets = encode_polar(contour, center)
    np.testing.assert_allclose(distances, 10, atol=1e-5)
    np.testing.assert_allclose(offsets, 2, atol=1e-4)
    decoded = polar_to_polygon(torch.tensor(center), torch.tensor(distances), torch.tensor(offsets))[0].numpy()
    np.testing.assert_allclose(decoded, contour, atol=1e-5)
    d, a = encode_polar(contour[:1], center)
    assert d[0, 1] == np.float32(1e-6) and a[0, 1] == 0


def test_piou_uses_unsquared_radii_as_equation_20():
    target = torch.ones(2, 36)*4
    predicted = target.clone().mul(2).requires_grad_()
    torch.testing.assert_close(polar_iou_loss(target, target), torch.zeros(2))
    torch.testing.assert_close(polar_iou_loss(predicted, target), torch.full((2,), math.log(2)))
    polar_iou_loss(predicted, target).mean().backward()
    assert torch.isfinite(predicted.grad).all() and predicted.grad.abs().sum() > 0


def test_dft_energy_parseval_and_fusion_gradients():
    x = torch.randn(2, 8, 7, 9, requires_grad=True)
    torch.testing.assert_close(FrequencyFusion.energy(x).flatten(), x.square().mean((1, 2, 3)))
    fusion = FrequencyFusion(8)
    low, high = fusion(x, x*.5)
    (low + high).square().mean().backward()
    assert torch.isfinite(x.grad).all() and fusion.scaling.grad.abs().sum() > 0


@pytest.mark.parametrize("shape", [(64, 64), (67, 81)])
def test_complete_network_losses_and_gradients(shape):
    torch.manual_seed(7)
    model = RPFNet(ModelConfig(num_classes=2, backbone="tiny", channels=16, pyramid_depth=2, head_depth=2))
    image, target = make_scene(7, 64)
    if shape != (64, 64):
        image = torch.nn.functional.pad(image, (0, shape[1]-64, 0, shape[0]-64))
        target["masks"] = torch.nn.functional.pad(target["masks"], (0, shape[1]-64, 0, shape[0]-64))
        target["ignore"] = torch.zeros(shape, dtype=torch.bool)
    output = model(image[None])
    assert output["semantic"].shape == (1, 2, *shape)
    assert len(output["classification"]) == 5
    flat = flatten_predictions(output)
    assert (flat["distances"] > 0).all() and (flat["angles"].abs() <= 5).all()
    losses = RPFNetLoss()(output, [target])
    assert losses["positive_points"] > 0
    losses["total"].backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_empty_image_does_not_create_nan_or_positive_samples():
    model = RPFNet(ModelConfig(num_classes=2, backbone="tiny", channels=16, pyramid_depth=2, head_depth=1))
    target = {"masks": torch.zeros(0, 64, 64, dtype=torch.bool), "labels": torch.zeros(0, dtype=torch.long)}
    loss = RPFNetLoss()(model(torch.rand(1, 3, 64, 64)), [target])
    assert loss["positive_points"] == 0 and torch.isfinite(loss["total"])
    loss["total"].backward()


def test_resnet50_backbone_and_batch_norm_freeze_without_download():
    model = RPFNet(ModelConfig(backbone="resnet50", channels=16, pyramid_depth=2, head_depth=1))
    model.train()
    assert all(not x.training for x in model.backbone.modules() if isinstance(x, torch.nn.BatchNorm2d))
    with torch.no_grad():
        output = model(torch.rand(1, 3, 65, 73))
    assert output["semantic"].shape == (1, 5, 65, 73)


def test_smaller_overlapping_instance_wins_assignment():
    masks = torch.zeros(2, 64, 64, dtype=torch.bool)
    masks[0, 4:60, 4:60] = True
    masks[1, 24:40, 24:40] = True
    assigned = assign_targets(torch.tensor([[28., 28.]]), torch.tensor([8]), torch.tensor([0]),
                              {"masks": masks, "labels": torch.tensor([0, 1])})
    assert assigned["owners"].item() == 1 and assigned["labels"].item() == 1
