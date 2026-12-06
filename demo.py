"""Run a self-contained CPU demonstration and export an offline interactive report."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from rpfnet import ModelConfig, RPFNet
from rpfnet.checkpoint import atomic_save, load_model, seed_everything
from rpfnet.inference import decode_instances, export_instances, render_overlay, restore_instances
from rpfnet.losses import RPFNetLoss
from rpfnet.synthetic import DEMO_CLASSES, make_scene


def data_uri(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def build_report(output, original, truth, predicted, summary):
    output = Path(output)
    ground = render_overlay(original, truth, DEMO_CLASSES) if truth else original
    overlay = render_overlay(original, predicted, summary["classes"])
    ground.save(output / "ground_truth.png")
    panel = Image.new("RGB", (960, 374), "#101c2b")
    draw = ImageDraw.Draw(panel)
    draw.text((18, 12), "RPFNet | INSTANCE SEGMENTATION DEMO", fill="#e9f2fb")
    for i, (label, image) in enumerate((("Input", original), ("Ground truth" if truth else "Input reference", ground), ("Model prediction", overlay))):
        panel.paste(image.resize((300, 300), Image.Resampling.NEAREST), (10 + i*320, 48))
        draw.text((10 + i*320, 30), label, fill="#a6bbcf")
    draw.text((18, 356), "Synthetic scenes demonstrate software behavior, not real-sonar accuracy." if truth else "Inference with the supplied checkpoint.", fill="#a6bbcf")
    panel.save(output / "preview.png")
    import html
    details = html.escape(json.dumps(summary, indent=2))
    prediction_list = "".join(f"<li>{html.escape(summary['classes'][x['label']])}: {x['score']:.3f}</li>" for x in predicted)
    report = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RPFNet instance segmentation demo</title><style>
:root{{color-scheme:dark}}*{{box-sizing:border-box}}body{{margin:0;background:#0c1520;color:#e9f2fb;font:16px/1.6 system-ui,sans-serif}}
main{{max-width:1120px;margin:auto;padding:42px 24px}}.eyebrow{{font:12px monospace;letter-spacing:.16em;color:#66d7b0}}h1{{font-size:36px;line-height:1.15}}
.intro{{max-width:760px;color:#adbed0}}.grid{{display:grid;grid-template-columns:2fr 1fr;gap:24px;margin:30px 0}}.card{{background:#142235;border:1px solid #29405a;border-radius:14px;padding:20px}}
.image{{position:relative;aspect-ratio:{original.width}/{original.height};background:#080f16}}.image img{{width:100%;height:100%;object-fit:contain;image-rendering:pixelated}}
#prediction{{position:absolute;inset:0;opacity:.7}}.controls{{display:flex;align-items:center;gap:15px;flex-wrap:wrap;margin:18px 0}}button{{background:#24485a;color:#eff;border:1px solid #468090;border-radius:6px;padding:8px 14px;cursor:pointer}}
input{{accent-color:#66d7b0}}.ref{{width:100%;image-rendering:pixelated}}pre{{overflow:auto;font:12px/1.6 monospace;color:#adbed0}}summary{{cursor:pointer}}.notice{{border-left:3px solid #66d7b0;padding:10px 18px;color:#adbed0}}
@media(max-width:720px){{.grid{{grid-template-columns:1fr}}h1{{font-size:28px}}}}</style></head>
<body><main><div class="eyebrow">SONAR VISION / RPFNET</div><h1>From frequency features<br>to individual object masks.</h1>
<p class="intro">A complete local demonstration of frequency feature fusion, recurrent residual attention and 36-point polar contours with semantic refinement.</p>
<div class="notice">{html.escape(summary['interpretation'])}</div><div class="grid"><section class="card"><h2>Prediction explorer</h2>
<div class="image"><img alt="Input image" src="{data_uri(original)}"><img id="prediction" alt="Predicted instances" src="{data_uri(overlay)}"></div>
<div class="controls"><label for="opacity">Overlay opacity</label><input id="opacity" type="range" min="0" max="100" value="70"><button id="toggle" type="button" aria-pressed="true">Hide prediction</button></div>
<p>{len(predicted)} predicted instances, score threshold {summary['score_threshold']:.3f}.</p><ul>{prediction_list or '<li>No instance exceeded the selected thresholds.</li>'}</ul></section>
<aside class="card"><h2>{'Ground truth' if truth else 'Input reference'}</h2><img class="ref" alt="Reference image" src="{data_uri(ground)}">
<p class="intro">No external images, scripts or network connection are needed to view this report.</p></aside></div>
<details class="card"><summary>Run settings and measured software output</summary><pre>{details}</pre></details></main>
<script>const opacity=document.getElementById('opacity'),prediction=document.getElementById('prediction'),toggle=document.getElementById('toggle');
opacity.addEventListener('input',()=>prediction.style.opacity=opacity.value/100);
toggle.addEventListener('click',()=>{{const hidden=prediction.style.visibility==='hidden';prediction.style.visibility=hidden?'visible':'hidden';toggle.textContent=hidden?'Hide prediction':'Show prediction';toggle.setAttribute('aria-pressed',String(hidden));}});</script></body></html>'''
    (output / "index.html").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="outputs/demo")
    parser.add_argument("--score-threshold", type=float, default=.05)
    parser.add_argument("--checkpoint")
    parser.add_argument("--image")
    args = parser.parse_args()
    if args.steps < 1 or args.size < 64 or args.threads < 1:
        parser.error("steps >= 1, size >= 64 and threads >= 1 are required")
    if bool(args.checkpoint) != bool(args.image):
        parser.error("Supply both --checkpoint and --image, or neither")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    start = time.perf_counter()
    device = torch.device(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    losses, truth = [], []
    if args.checkpoint:
        model, checkpoint = load_model(args.checkpoint, device)
        with Image.open(args.image) as stream:
            original = stream.convert("RGB")
        image = torch.from_numpy(np.array(original.resize((args.size, args.size)))).permute(2, 0, 1).float()/255
        classes = checkpoint["classes"]
    else:
        config = ModelConfig(num_classes=2, backbone="tiny", channels=32, pyramid_depth=3, head_depth=2)
        model = RPFNet(config).to(device)
        criterion = RPFNetLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=.002)
        scenes = [make_scene(args.seed + i, args.size) for i in range(4)]
        batch = torch.stack([x[0] for x in scenes]).to(device)
        model.train()
        for step in range(args.steps):
            values = criterion(model(batch), [x[1] for x in scenes])
            if not torch.isfinite(values["total"]):
                raise FloatingPointError("Nonfinite demo loss")
            optimizer.zero_grad(set_to_none=True)
            values["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            losses.append({key: float(value.detach()) for key, value in values.items() if isinstance(value, torch.Tensor)})
        image, target = make_scene(args.seed + 1000, args.size)
        original = Image.fromarray((image.permute(1, 2, 0).numpy()*255).astype(np.uint8))
        truth = [{"mask": mask.numpy(), "label": int(label), "score": 1.,
                  "box": [int(torch.where(mask)[1].min()), int(torch.where(mask)[0].min()),
                          int(torch.where(mask)[1].max()+1), int(torch.where(mask)[0].max()+1)]}
                 for mask, label in zip(target["masks"], target["labels"])]
        classes = DEMO_CLASSES
        atomic_save({"model": model.state_dict(), "model_config": config.to_dict(), "classes": classes,
                     "category_ids": [1, 2], "synthetic_only": True}, output / "demo.pt")
    model.eval()
    with torch.no_grad():
        prediction = decode_instances(model(image[None].to(device)), score_threshold=args.score_threshold, max_detections=10)[0]
    prediction = restore_instances(prediction, (args.size, args.size), (original.height, original.width))
    export_instances(original, prediction, classes, output)
    summary = {"mode": "checkpoint" if args.checkpoint else "synthetic", "seed": args.seed,
               "training_steps": len(losses), "losses": losses, "classes": classes, "size": args.size,
               "model_config": model.config.to_dict(), "score_threshold": args.score_threshold,
               "instances": len(prediction), "seconds": round(time.perf_counter()-start, 3),
               "torch": torch.__version__, "device": str(device),
               "interpretation": "Procedurally generated scenes with two synthetic object classes. All model parameters are trained briefly. This is a software demonstration, not real-sonar accuracy or paper-table results." if truth else "Inference using the supplied model checkpoint. Interpret predictions according to that checkpoint's training data."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    build_report(output, original, truth, prediction, summary)
    print(f"RPFNet: {len(losses)} training updates, {len(prediction)} instances, {summary['seconds']}s. Open {output.resolve() / 'index.html'}")


if __name__ == "__main__":
    main()
