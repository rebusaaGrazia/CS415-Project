"""Operational demo for the video: classify one MRI image with a saved checkpoint.

Copy into the repo's training/ folder and run from the repo root, e.g.
    python training/demo_predict.py data_cleaned/Testing/glioma/Te-gl_10.jpg
    python training/demo_predict.py path/to/image.jpg --config se_early --seed 42 --show

Uses the same preprocessing as training (crop black border -> pad to square ->
224x224 -> ImageNet normalization), so the prediction is a real model output.
"""
from pathlib import Path
import argparse
import sys

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "implementation"))
sys.path.insert(0, str(ROOT / "dataset"))

from attention_resnet import AttentionResNet18          # noqa: E402
from dataloader import get_transform, CLASSES          # noqa: E402

parser = argparse.ArgumentParser(description="Brain tumor MRI classification demo")
parser.add_argument("image", help="path to an MRI image (jpg/png)")
parser.add_argument("--config", default="cbam_early")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--show", action="store_true", help="display the image with its prediction")
args = parser.parse_args()

attention, placement = ("none", None) if args.config == "baseline" else args.config.split("_")
ckpt = ROOT / "training" / "checkpoints" / f"{args.config}_seed{args.seed}_best.pth"

device = torch.device("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")
model = AttentionResNet18(attention_type=attention, placement=placement,
                          num_classes=4, pretrained=False).to(device)
model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
model.eval()

with Image.open(args.image) as img:
    rgb = img.convert("RGB")
x = get_transform(training=False)(rgb).unsqueeze(0).to(device)

with torch.inference_mode():
    probs = torch.softmax(model(x), dim=1)[0].cpu()

pred = int(probs.argmax())
true = Path(args.image).parent.name           # folder name = ground truth, if known
print(f"Model      : {args.config} (seed {args.seed})")
print(f"Image      : {args.image}")
if true in CLASSES:
    print(f"True class : {true}")
print(f"Prediction : {CLASSES[pred]}  (confidence {probs[pred]:.3f})\n")
for name, p in sorted(zip(CLASSES, probs.tolist()), key=lambda t: -t[1]):
    print(f"  {name:<11s} {p:6.3f}  {'#' * int(round(p * 40))}")

if args.show:
    import matplotlib.pyplot as plt
    plt.imshow(rgb)
    plt.axis("off")
    plt.title(f"Prediction: {CLASSES[pred]} ({probs[pred]:.2f})"
              + (f" | True: {true}" if true in CLASSES else ""))
    plt.show()
