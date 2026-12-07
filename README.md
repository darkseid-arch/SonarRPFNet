# RPFNet: Recurrent Pyramid Frequency Feature Fusion Network

PyTorch code accompanying **RPFNet: Recurrent Pyramid Frequency Feature Fusion Network for Instance Segmentation in Side-Scan Sonar Images**.

> Zhen Wang, Shanwen Zhang, Chuanlei Zhang and Buhong Wang. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2023.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Citation](#citation) | [License](#license)

## Overview

RPFNet combines a pyramid frequency feature fusion network (PFN), recurrent residual attention mechanism (RRAM), polar contour prediction and C-ROI semantic segmentation for side-scan sonar instance segmentation. The repository includes dataset conversion, five-term training loss, checkpoint resumption, COCO mask evaluation, image inference and an offline demonstration.

## Interactive demo

Run a complete example without downloading a dataset or pretrained weights:

```bash
python -m pip install -r requirements.txt
python demo.py
```

Open `outputs/demo/index.html` to adjust overlay opacity and show or hide predicted instances. The default command trains the complete small model for 80 updates on four procedural scenes and predicts a separately generated scene. All report images are embedded, so the page works offline.

![RPFNet synthetic instance segmentation demo](demo_preview.png)

A ready-made [offline demo](demo.html) is included. Download it and open it locally; GitHub's file viewer displays its HTML source. The synthetic demonstration checks the software pipeline and does not measure real-sonar accuracy or reproduce the paper's tables. See [DEMO.md](DEMO.md) for settings, outputs and trained-checkpoint mode.

## Method

| Component | Purpose | Implementation |
| --- | --- | --- |
| Backbone | Features at strides 8, 16 and 32 | `Backbone` |
| Primary pyramid | Residual hourglass and multiscale shortcut features | `PrimaryPyramid` |
| L-FEP / H-FEP | Nearest-neighbor and transposed-convolution enhancement paths | `PrimaryPyramid.low`, `PrimaryPyramid.high` |
| Frequency fusion | DFT energy, Gaussian coefficients and local weighted fusion | `FrequencyFusion` |
| RRAM | Recurrent residual clusters and joint attention | `RRAM`, `RecurrentCluster` |
| Polar head | Category, centerness, 36 radii and 36 angular offsets | `PolarHead` |
| Semantic head | Multilevel fusion and C-ROI semantic supervision | `SemanticHead`, `RPFNetLoss` |
| Objective | Focal + centerness BCE + polar IoU + angular Smooth-L1 + semantic BCE | `RPFNetLoss` |

The 36 initial angles are 5, 15, ..., 355 degrees. Angular offsets are bounded to +/-5 degrees, and coordinates follow `x = cx + r*sin(theta)`, `y = cy + r*cos(theta)`. Each angular bin selects the farthest ground-truth boundary point.

Equation mappings, routing, target assignment and configuration choices are documented in [IMPLEMENTATION.md](IMPLEMENTATION.md). The paper does not specify every layer width, assignment rule or loss weight; the release exposes these choices explicitly.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

Use Python 3.10+ and a matching PyTorch/TorchVision pair. The completed CPU checks used Python 3.12.16, PyTorch 2.5.1 and TorchVision 0.20.1.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

For CUDA, install the PyTorch build appropriate for your GPU before the requirements. The [TorchVision model documentation](https://docs.pytorch.org/vision/main/models.html) describes the explicit pretrained-weight API used by the backbone. Existing checkpoint loading does not download ImageNet weights. GPU operation has not been verified in this release.

## Data Preparation

Use COCO instance segmentation annotations with `images`, `annotations` and `categories`. Both polygon segmentations and COCO RLE masks are supported through `pycocotools`. Images are converted to RGB, including grayscale sonar files. Category IDs may be noncontiguous; their sorted IDs and names are stored in checkpoints.

```text
data/ssis/
  images/
    example.png
  annotations.json
  splits/
    train.json
    val.json
    test.json
```

Convert LabelMe polygons to COCO annotations:

```bash
python prepare_data.py labelme --labels data/ssis/labelme --images data/ssis/images --output data/ssis/annotations.json
```

The default class order is `aircraft,human_body,ship,car,mine`; supply `--classes` for other labels. LabelMe shapes must use these exact names. Polygons with the same category and non-null `group_id` form one instance. Different polygons without a `group_id` remain separate instances. Hole masks should be supplied as COCO RLE rather than overlapping LabelMe polygons.

Split original images before augmentation. For the paper's stated 1,250-image dataset:

```bash
python prepare_data.py split --annotations data/ssis/annotations.json --train-count 800 --val-count 200 --output data/ssis/splits
```

The remainder becomes the test set. Without exact counts, the default train/val/test fractions are approximately 0.64/0.16/0.20. For correlated images, add `--groups groups.json`, mapping image filenames to survey/source groups. Groups remain disjoint; group-based fractions can yield different image proportions. Training rejects shared image paths, shared source groups and mismatched category mappings between train and validation.

COCO `file_name` paths resolve under the `--images` directory. All annotations need valid instance masks; crowd regions are excluded from positive assignment and ignored for negative classification. Images without foreground instances are supported.

## Training

```bash
python run.py train --config configs/paper.json --images data/ssis/images --train data/ssis/splits/train.json --val data/ssis/splits/val.json --output runs/ssis --device cuda
```

`configs/paper.json` uses five classes, a ResNet-50 backbone, 256-channel features, 128x128 training inputs, Adam, batch size 32 and an initial learning rate of 1e-4. The rate stays constant for 20 epochs, then decreases linearly to 1e-6. ImageNet initialization is enabled and can download weights on the first training run. Set `pretrained` to `false` for offline initialization.

The original paper specifies the first 20 epochs but does not give a total epoch count, an exact ResNet variant, both remaining loss weights or every internal width. The 100-epoch schedule and corresponding exposed defaults are release settings. `repeat=8` provides eight stochastic views per original training image using rotations and flips; no augmented copies enter validation or test data.

Continue an interrupted run using the same configuration, data paths and training schedule:

```bash
python run.py train --config configs/paper.json --images data/ssis/images --train data/ssis/splits/train.json --val data/ssis/splits/val.json --output runs/ssis --resume runs/ssis/last.pt --device cuda
```

Checkpoints store model/optimizer state, category mappings, training settings and random states. `best.pt` is selected by validation loss; `last.pt` records the latest complete epoch. `history.jsonl` stores measured component losses. The resume test verifies identical CPU parameters after an interrupted and uninterrupted two-epoch run. Reproducibility across devices or library versions is not assumed.

To check the full CLI using procedural data:

```bash
python prepare_data.py demo --output data/demo
python run.py train --config configs/cpu.json --images data/demo/images --train data/demo/splits/train.json --val data/demo/splits/val.json --output runs/demo
python run.py evaluate --checkpoint runs/demo/best.pt --images data/demo/images --annotations data/demo/splits/test.json --size 96 --output runs/demo/evaluation
```

The CPU configuration has two synthetic classes and reduced widths. For a custom dataset, set `model.num_classes` to its category count. The paper configuration is substantially larger; choose batch size for available memory.

## Evaluation

```bash
python run.py evaluate --checkpoint runs/ssis/best.pt --images data/ssis/images --annotations data/ssis/splits/test.json --size 256 --output runs/ssis/test --device cuda
```

The command restores masks to each original image size and writes COCO RLE predictions and `metrics.json`. Evaluation uses the [official COCO API](https://github.com/cocodataset/cocoapi) for mask AP, AP50, AP75, size-specific AP and recall. Missing size categories produce `null` rather than a fabricated zero. Empty prediction sets are evaluated correctly. The evaluator uses the original annotation areas for COCO size groups.

The defaults follow the stated confidence threshold 0.05, NMS threshold 0.5 and mask threshold 0.5. NMS is class-aware mask IoU in this implementation. A maximum of 100 detections per image is retained. Scores are category probability multiplied by predicted centerness.

## Inference

```bash
python run.py predict --checkpoint runs/ssis/best.pt --image data/ssis/images/example.png --size 256 --output predictions/example --device cpu
```

Outputs include the input, overlay, a 16-bit instance-ID image, individual binary instance masks and `instances.json` with categories, confidence, boxes and polar polygons. Instance IDs start at 1; zero is background. Individual masks preserve overlaps; the single ID image assigns overlapping pixels to the higher-ranked prediction. Image labels show instance ID and confidence; category names remain in the JSON report.

## Repository Structure

```text
rpfnet/             Model, polar geometry, targets, losses, data and evaluation
configs/            Paper-oriented and compact CPU configurations
tests/              Geometry, gradients, data, COCO metrics and workflow checks
run.py              Training, evaluation and image inference
prepare_data.py     LabelMe conversion, grouped splitting and procedural data
demo.py             Synthetic training and trained-checkpoint demo
demo.html           Ready-made offline demo
DEMO.md             Demo usage and interpretation
IMPLEMENTATION.md   Paper-to-code mappings and exposed implementation choices
VALIDATION.md       Completed checks and their scope
CITATION.cff        Paper citation metadata
```

## Validation

See [VALIDATION.md](VALIDATION.md) for the completed CPU tests and measured demo run. No SSIS data, real-data pretrained RPFNet checkpoint or measured SSIS benchmark scores are bundled. The paper's Table I reports AP 42.6, AP50 68.9 and AP75 50.2 for RPFNet; those publication values are separate from this release's software tests. The paper's multiscale RPFNet+ experiment is outside the single-scale configuration provided here.

## Citation

```bibtex
@article{wang2023rpfnet,
  title={RPFNet: Recurrent Pyramid Frequency Feature Fusion Network for Instance Segmentation in Side-Scan Sonar Images},
  author={Wang, Zhen and Zhang, Shanwen and Zhang, Chuanlei and Wang, Buhong},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year={2023},
  doi={10.1109/JSTARS.2023.3266383}
}
```

## License

A software license has not been assigned in this package. The paper's publication license does not automatically select the code license. The rights holder can add the intended software license before distribution.
