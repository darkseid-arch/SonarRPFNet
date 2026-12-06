# RPFNet visual demo

## Quick start

```bash
python -m pip install -r requirements.txt
python demo.py
```

Open `outputs/demo/index.html` in a browser. Use the opacity slider and visibility button to inspect the predicted instance masks. No dataset, network connection or pretrained checkpoint is needed by the default demo. A prepared [demo.html](demo.html) and [preview](demo_preview.png) are also included.

## Execution settings

The default command trains all parameters of the small complete RPFNet for 80 updates on four procedural sonar-like scenes. Its two classes are `elongated_object` and `compact_object`. A fifth, independently generated scene is used for inference. The random seed defaults to 7.

```bash
python demo.py --steps 120 --size 96 --seed 7 --threads 2 --output outputs/longer_demo
```

Default settings: CPU, two threads, 96x96 inputs, 32 feature channels, pyramid depth 3, head depth 2 and two recurrent steps. Sizes must be at least 64; steps and thread counts must be positive. `--device cuda` selects an available GPU, but completed validation used CPU only.

The complete prediction path runs: backbone, PFN, frequency-energy fusion, RRAM, four polar outputs, semantic refinement and class-aware mask NMS. No predicted mask is copied from the synthetic ground truth. Ground truth appears only as the reference panel and training supervision.

## Outputs

The command saves `input.png`, `ground_truth.png`, `overlay.png`, `instance_ids.png`, individual `instance_*.png` masks, `instances.json`, `preview.png`, `summary.json`, `demo.pt` and `index.html`. The JSON summary contains component losses, measured runtime, seed, model configuration and detection count. Image labels show instance ID and confidence; the full category names are in the page's instance list and JSON output.

The HTML file embeds its images and uses only local JavaScript. GitHub displays HTML as source, so download `demo.html` to view the interactive report. Reusing an output folder overwrites matching files; use a new folder when keeping several runs.

## Use a trained checkpoint

```bash
python demo.py --checkpoint runs/ssis/best.pt --image data/ssis/images/example.png --size 256 --output outputs/my_image
```

This mode skips synthetic training and uses the checkpoint's model settings and class mapping. Images and predicted masks are restored to the original dimensions. The same mode can reopen `outputs/demo/demo.pt` for a saved synthetic model, but that model has only the two synthetic classes.

## Interpretation

The included preview demonstrates software behavior on procedural images. Its loss decrease, instance scores and detection count are not real-sonar accuracy, class calibration, noise robustness or paper-table results. The compact demo settings differ from the paper-oriented configuration. No measured SSIS AP result is claimed.
