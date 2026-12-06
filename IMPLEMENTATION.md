# Model implementation

Equation and figure references follow Wang et al., RPFNet, IEEE JSTARS 2023, DOI 10.1109/JSTARS.2023.3266383. This document records the behavior of the accompanying code and the choices needed where the article leaves implementation details open.

| Paper location | Code | Behavior |
| --- | --- | --- |
| Fig. 2 | `RPFNet`, `Backbone`, `PFN` | Three backbone scales and five prediction levels at strides 8/16/32/64/128 |
| Figs. 3-6, Eqs. 1-6 | `PrimaryPyramid` | Residual hourglass encoder, nearest-neighbor low path and transposed-convolution high path with shortcuts |
| Eqs. 7-12 | `FrequencyFusion` | Shared 3x3 local projection and independent coefficients derived from normalized DFT energy |
| Fig. 7, Eqs. 13-17 | `RecurrentCluster`, `RRAM` | Two recurrent clusters per stream, residual additions, 1x1 projections, ReLU and sigmoid attention |
| Fig. 8, Eqs. 18-19 | `encode_polar`, `polar_to_polygon` | 36 angular bins, farthest boundary point, radii and +/-5-degree angle offsets |
| Eqs. 20-21, 26-28 | `RPFNetLoss` | Focal, BCE centerness, unsquared-radius polar IoU, degree-valued Smooth-L1 and semantic BCE |
| Figs. 9-10, Eqs. 22-25 | `SemanticHead`, `RPFNetLoss` | Multiscale convolution/upsampling, contour-derived rectangle and cropped semantic loss |

## Backbone and frequency paths

The default paper-oriented configuration uses TorchVision ResNet-50, ImageNet V1 weights and C3/C4/C5 outputs. Two stride-2 convolutions supply the extra levels. The paper does not state a ResNet depth; `resnet101` is also supported. `tiny` is a separate small demonstration backbone, not a claim about the paper's encoder.

Each backbone scale is projected to a common width, with top-down nearest-neighbor additions. Each of the five levels then has a residual hourglass encoder and two decoders. `pyramid_depth=4` determines the number of internal resolutions. Max pooling uses ceiling division so small and odd feature maps remain valid. Low-path decoding uses nearest-neighbor resize; high-path decoding uses transposed convolution, then explicit spatial alignment to the matching shortcut.

Frequency names refer to these learned enhancement paths. The model does not replace them with an FFT cutoff filter. Fourier transforms are used to compute the fusion energies described in Eqs. 9-12.

For a feature tensor `Y`, the DFT uses `norm="forward"`. Energy is the spatial sum of squared complex magnitudes, averaged over channels independently for each image. This fixes the otherwise unspecified channel reduction. It equals the spatial/channel mean squared feature amplitude by Parseval's identity. Each path has a learnable scaling factor `sigmoid(a)` in [0, 1]:

```text
energy = mean_channels(sum_spatial(abs(FFT2(Y)/(H*W))**2))
coefficient = sigmoid(a) / sqrt(2*pi) * exp(-0.5*(energy - 0.1)**2)
```

The exponent is bounded below at -60 for finite-precision stability. Coefficients are independent, not softmax-normalized. A shared 3x3 convolution performs the local neighborhood projection after spatial alignment. The second repeated `Y_H` in the paper's Eq. 8 is interpreted as the low-path term consistent with Eq. 7 and the accompanying text; no half-coordinate indexing is applied after both paths already reach the same resolution.

RRAM uses separate low/high streams, two recurrent clusters per stream and shared convolution weights within each cluster's recurrent steps. The default recurrence count is 2. The gate comes from the residual-enriched streams; it modulates the sum of the incoming frequency streams. GroupNorm supplies feature normalization in new convolution blocks. ResNet batch statistics remain frozen during training, while affine parameters remain trainable. These normalization and sharing choices are release settings.

## Polar targets and point assignment

Each feature cell represents a point at `((x+0.5)*stride, (y+0.5)*stride)`. Points outside the resized image are ignored. A positive must be inside an instance mask, lie within `center_radius*stride` of its mask centroid, and match the object's maximum bounding-box side to the level ranges `(0,64]`, `(64,128]`, `(128,256]`, `(256,512]`, `(512,infinity)`. Smaller overlapping instances win. The paper does not provide this assignment algorithm; these FCOS-style ranges and center sampling make it explicit and configurable.

Boundary coordinates use foreground-pixel centers. Angles use `atan2(dx,dy)`, matching the paper's sine/cosine coordinate convention. Each 10-degree bin chooses its farthest boundary pixel. Empty bins use radius `1e-6` and zero offset as stated in the paper. Predicted distances use positive Softplus values multiplied by the feature stride. Predicted angular offsets use `5*tanh(logit)` degrees.

The article does not define a polar-centerness target formula. This release uses `sqrt(min_radius/max_radius)` at each assigned point. Classification confidence is multiplied by predicted centerness at inference. Very small masks with no valid sampled center receive no positive polar target; empty-image batches still have a valid classification objective.

## Five-term objective and C-ROI

The focal defaults follow the article's literal alpha=0.25 and gamma=0.2. Gamma is not silently changed to the common value 2.0. Foreground categories use independent sigmoid logits; negatives use the complementary focal alpha. Classification is normalized by the number of positives, with a minimum divisor of one.

Centerness uses BCE-with-logits. Polar IoU is exactly the log of the sum of pairwise maximum radii divided by the sum of pairwise minimum radii, without squaring the radii. Polar loss is weighted by target centerness. Angular Smooth-L1 is computed in degrees and summed across 36 rays before averaging positive points.

The semantic head progressively aligns the stride-32/16/8 features, adds them and restores the full input resolution. Per-category sigmoid logits use binary semantic targets, allowing different-category masks to overlap. For each assigned instance, its highest-target-centerness positive supplies a predicted contour rectangle. Rectangle coordinates are detached and expanded by `crop_padding` pixels; the semantic BCE is calculated only in those regions. Crowd pixels are ignored. `roi_source="ground_truth"` is an optional teacher-region variant; the default is `predicted`.

Lambda_center and lambda_mask are 1 as stated in the article. Lambda_angle=0.2, lambda_semantic=1, crop padding=4, radius=1.5 and the semantic BCE formulation are exposed implementation choices rather than recovered experimental values. The crop is not differentiable; semantic gradients reach the feature/semantic paths, not the detached rectangle coordinates.

## Training and inference

Paper-oriented training uses square 128-pixel inputs, Adam, batch size 32, newly added convolution weights drawn from N(0,0.01), zero biases except the 0.01 foreground prior, and ImageNet backbone initialization. Eight stochastic rotations/flips are sampled per source image per epoch. The paper does not give total epochs; this release supplies 100, holding 1e-4 for epochs 1-20 and linearly reaching 1e-6 at epoch 100. Training checkpoints are selected by validation loss.

The default inference input is 256x256. Category probability times centerness is thresholded at 0.05. Candidate contours are rasterized and intersected with class semantic probabilities >=0.5 inside expanded C-ROIs. Duplicate masks undergo class-aware mask-IoU NMS at 0.5. The paper does not specify whether NMS uses boxes or masks; mask IoU is the chosen implementation. Candidate limits and thresholds are exposed. Predicted masks and polygons are restored to original dimensions before export or COCO evaluation. The single-scale training setup does not implement the paper's multiscale RPFNet+ schedule.

## Provenance and experimental scope

This package was written against the supplied article. No archival training source, original split identifiers, SSIS images or trained real-sonar checkpoints were provided with this task. Accordingly, the software checks establish functioning code and recorded behavior; they do not establish source-level identity with an earlier implementation or reproduce the published benchmark scores.
