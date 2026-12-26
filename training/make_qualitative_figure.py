"""Qualitative results figure (Fig. 3 of the final report).

Runs ONE saved checkpoint over the held-out test set and saves a 2x3 grid:
top row = correct predictions (glioma, meningioma, pituitary),
bottom row = errors (glioma->meningioma, glioma->notumor, one other error).
Examples are drawn at random (fixed seed) from each category, not picked by
confidence, so the figure does not cherry-pick.

Copy this file into the repo's training/ folder and run from the repo root:
    python training/make_qualitative_figure.py --config cbam_early --seed 42

Outputs (training/results/qualitative/):
    qualitative.pdf / .png         -> copy qualitative.pdf into the report's figures/
    test_predictions_<run>.csv     -> every test image with label, prediction, confidence
"""
from pathlib import Path
import argparse
import csv
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "implementation"))
sys.path.insert(0, str(ROOT / "dataset"))

from attention_resnet import AttentionResNet18          # noqa: E402
from dataloader import BrainTumorDataset, CLASSES, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

PRETTY = {"glioma": "Glioma", "meningioma": "Meningioma",
          "notumor": "No-tumor", "pituitary": "Pituitary"}

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="cbam_early",
                    help="baseline, se_early, ..., cbam_late")
parser.add_argument("--seed", type=int, default=42, help="training seed of the checkpoint")
parser.add_argument("--pick-seed", type=int, default=0, help="seed for random example choice")
args = parser.parse_args()

if args.config == "baseline":
    attention, placement = "none", None
else:
    attention, placement = args.config.split("_")

run = f"{args.config}_seed{args.seed}"
ckpt = ROOT / "training" / "checkpoints" / f"{run}_best.pth"
out_dir = ROOT / "training" / "results" / "qualitative"
out_dir.mkdir(parents=True, exist_ok=True)

device = torch.device("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")

model = AttentionResNet18(attention_type=attention, placement=placement,
                          num_classes=4, pretrained=False).to(device)
model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
model.eval()

dataset = BrainTumorDataset("test")
assert len(dataset) == 1584, "unexpected test-set size"

rows = []
with torch.inference_mode():
    for i in range(len(dataset)):
        image, label = dataset[i]
        probs = torch.softmax(model(image.unsqueeze(0).to(device)), dim=1)[0].cpu()
        pred = int(probs.argmax())
        rows.append({"index": i, "path": dataset.paths[i],
                     "true": CLASSES[label], "pred": CLASSES[pred],
                     "confidence": float(probs[pred])})

with open(out_dir / f"test_predictions_{run}.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

wrong = [r for r in rows if r["true"] != r["pred"]]
print(f"{run}: {len(rows) - len(wrong)}/{len(rows)} correct, {len(wrong)} errors")
pairs = {}
for r in wrong:
    pairs[(r["true"], r["pred"])] = pairs.get((r["true"], r["pred"]), 0) + 1
for (t, p), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
    print(f"  {t:>10s} -> {p:<10s} {n}")

rng = random.Random(args.pick_seed)


def pick(cond, exclude=()):
    pool = [r for r in rows if cond(r) and r["index"] not in exclude]
    return rng.choice(pool) if pool else None


chosen = [
    pick(lambda r: r["true"] == r["pred"] == "glioma"),
    pick(lambda r: r["true"] == r["pred"] == "meningioma"),
    pick(lambda r: r["true"] == r["pred"] == "pituitary"),
    pick(lambda r: r["true"] == "glioma" and r["pred"] == "meningioma"),
    pick(lambda r: r["true"] == "glioma" and r["pred"] == "notumor"),
]
used = {c["index"] for c in chosen if c}
# Third failure: most frequent error type other than the two above, else any error.
others = [k for k, _ in sorted(pairs.items(), key=lambda kv: -kv[1])
          if k not in (("glioma", "meningioma"), ("glioma", "notumor"))]
if others:
    t, p = others[0]
    chosen.append(pick(lambda r: r["true"] == t and r["pred"] == p, used))
else:
    chosen.append(pick(lambda r: r["true"] != r["pred"], used))

mean = np.array(IMAGENET_MEAN)[:, None, None]
std = np.array(IMAGENET_STD)[:, None, None]

plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, axes = plt.subplots(2, 3, figsize=(3.5, 2.75))
for ax, r in zip(axes.flat, chosen):
    ax.axis("off")
    if r is None:
        ax.text(0.5, 0.5, "no such case", ha="center", va="center", transform=ax.transAxes)
        continue
    img = dataset[r["index"]][0].numpy() * std + mean     # undo ImageNet normalization
    ax.imshow(np.clip(img.transpose(1, 2, 0), 0, 1))
    ok = r["true"] == r["pred"]
    ax.set_title(f"GT: {PRETTY[r['true']]}\nPred: {PRETTY[r['pred']]} ({r['confidence']:.2f})",
                 fontsize=6.5, color="#1b7837" if ok else "#b2182b", pad=2)
fig.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.2)
fig.savefig(out_dir / "qualitative.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(out_dir / "qualitative.png", dpi=300, bbox_inches="tight", pad_inches=0.01)

print("\nChosen examples (cite these in the report text):")
for r in chosen:
    if r:
        print(f"  {r['path']}: GT={r['true']} pred={r['pred']} conf={r['confidence']:.3f}")
print("Saved", out_dir / "qualitative.pdf")
