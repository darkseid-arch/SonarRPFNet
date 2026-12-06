# Software validation

Completed on 2026-12-06 using Windows, Python 3.12.16, PyTorch 2.5.1+cpu, TorchVision 0.20.1+cpu, NumPy 2.3.5, Pillow 13.0.0 and pycocotools 2.0.11. CPU runs used two PyTorch threads. The code is written for Python 3.10+; the GitHub Actions matrix is supplied but has not been run remotely by this task.

## Automated tests

```text
python -m pytest -q
17 passed in 23.46s
```

The tests cover:

- Polar coordinate conventions, radius/angle recovery and missing angular bins.
- The unsquared-radius polar IoU formula and finite gradients.
- DFT energy equivalence to mean squared amplitude and frequency-fusion gradients.
- Complete network/loss backward passes, including odd input dimensions and every model parameter.
- Empty foreground images and overlapping-instance assignment.
- ResNet-50 inference without downloads and frozen backbone batch statistics.
- Class-aware mask NMS, confidence multiplication and semantic mask refinement.
- Restoration from square inputs to original non-square dimensions.
- COCO RLE loading, LabelMe grouped polygons and train/validation leakage checks.
- Standard COCO mask AP on perfect predictions and empty detection sets.
- Exact CPU parameter equality between interrupted/resumed and uninterrupted training.
- CLI checkpoint prediction/evaluation and generated image files.
- Demo CLI output, finite training loss and a self-contained report.

The observed 39 warnings are NumPy copy-keyword deprecation messages from pycocotools 2.0.11's mask decoder. They did not fail the tests. They are not suppressed in the test configuration.

## Paper-oriented model forward checks

The full ResNet-50, 256-channel configuration contains 111,259,303 trainable parameters. With random initialization and ImageNet downloads disabled, its CPU forward pass produced finite outputs at both stated image sizes:

| Input | Semantic output | Polar distance output spatial sizes |
| --- | --- | --- |
| 128x128 | 1x5x128x128 | 16x16, 8x8, 4x4, 2x2, 1x1 |
| 256x256 | 1x5x256x256 | 32x32, 16x16, 8x8, 4x4, 2x2 |

These checks verify the configuration's tensor flow. Full-width training, ImageNet weight download, CUDA and multi-GPU behavior were not tested.

## Completed default demo

```text
python demo.py
80 training updates; 2 predicted instances; 22.488 seconds on CPU
```

The demo trains the entire small model on four synthetic scenes and predicts a separately generated scene. It exports valid input/reference/overlay/ID-mask images, separate instance masks, JSON metadata, a synthetic checkpoint and an offline HTML page. The prepared `demo.html` and `demo_preview.png` were copied from this run. The preview was visually inspected. The embedded JavaScript's opacity control, visibility toggle, accessibility state and embedded-image sources were also checked independently with Node.js.

## Training CLI check

The included `prepare_data.py demo` command generated eight procedural scenes and disjoint 5/1/2 image splits. The `configs/cpu.json` CLI completed all four epochs with finite training and validation losses and wrote `best.pt`, `last.pt`, `history.jsonl` and `config.json`.

## Scope

These checks verify implementation behavior, file formats and software interfaces. They do not measure SSIS accuracy, real-sonar generalization, calibrated confidence, speed on the paper's GPU or the paper's noise-robustness experiments. No publication AP values are presented as measurements from these checks. Detailed equation mappings and unresolved experimental choices are listed in [IMPLEMENTATION.md](IMPLEMENTATION.md). Machine-readable local check details are in [docs/validation.json](docs/validation.json).
