#!/usr/bin/env python3
"""Step 2 (training PC, GPU): fine-tune MobileNetV2 on the prepared folders,
report the test confusion matrix, export a fixed-shape ONNX.

Needs: Python 3.10+, torch + torchvision with CUDA (an RTX 50-series card
needs a CUDA 12.8 build of PyTorch), onnx, numpy, pillow.

Usage (PowerShell):
  python train_classifier.py --data D:\\wimz\\pose_ds --out D:\\wimz\\pose_run1
Writes: best.pt, pose_cls.onnx, report.txt (confusion matrix on the test days)
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms as T

from common import CLASSES, IMG, MEAN_255, STD_255

MEAN = [m / 255.0 for m in MEAN_255]
STD = [s / 255.0 for s in STD_255]


def folder(root, tf):
    ds = torchvision.datasets.ImageFolder(str(root), transform=tf)
    remap = {ds.class_to_idx[c]: CLASSES.index(c) for c in ds.class_to_idx}      # folder order -> CLASSES order
    assert set(ds.class_to_idx) <= set(CLASSES), f"unexpected class folders: {ds.class_to_idx}"
    ds.samples = [(p, remap[y]) for p, y in ds.samples]
    ds.targets = [y for _, y in ds.samples]
    return ds


def confusion(model, loader, dev):
    m = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            p = model(x.to(dev)).argmax(1).cpu().numpy()
            for t, q in zip(y.numpy(), p):
                m[t, q] += 1
    return m


def show(m, title):
    lines = [title, "rows = true, columns = predicted", f"{'':8}" + "".join(f"{c:>8}" for c in CLASSES) + f"{'recall':>9}"]
    for i, c in enumerate(CLASSES):
        tot = m[i].sum()
        lines.append(f"{c:8}" + "".join(f"{v:>8}" for v in m[i]) + (f"{m[i, i] / tot:>9.2f}" if tot else f"{'-':>9}"))
    lines.append(f"accuracy {np.trace(m) / max(m.sum(), 1):.3f}  ({m.sum()} crops)")
    li = CLASSES.index("lie")
    lines.append(f"called lie but was not: {m[:, li].sum() - m[li, li]} | called sit but was other: "
                 f"{m[CLASSES.index('other'), CLASSES.index('sit')]}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    # The crops are already letterboxed to 224. Augment gently: the whole dog
    # must stay in the picture, and up/down must stay up/down.
    train_tf = T.Compose([
        T.RandomApply([T.RandomAffine(degrees=6, translate=(0.05, 0.05), scale=(0.85, 1.0), fill=114)], p=0.7),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
        T.RandomGrayscale(p=0.15),                       # night / IR frames carry no colour
        T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    tr, va, te = folder(data / "train", train_tf), folder(data / "val", eval_tf), folder(data / "test", eval_tf)
    counts = collections.Counter(tr.targets)
    print("train per class:", {CLASSES[k]: v for k, v in sorted(counts.items())})
    weights = [1.0 / counts[y] for y in tr.targets]      # balance classes by sampling, not by loss weights
    tl = DataLoader(tr, batch_size=a.batch, sampler=WeightedRandomSampler(weights, len(weights)),
                    num_workers=a.workers, drop_last=True)
    vl = DataLoader(va, batch_size=a.batch, num_workers=a.workers)
    xl = DataLoader(te, batch_size=a.batch, num_workers=a.workers)

    model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tl))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best = -1.0
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for x, y in tl:
            opt.zero_grad()
            loss = loss_fn(model(x.to(dev)), y.to(dev))
            loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        m = confusion(model, vl, dev)
        # Selection score: mean per-class recall on validation (plain accuracy would favour sit).
        score = float(np.mean([m[i, i] / m[i].sum() for i in range(len(CLASSES)) if m[i].sum()]))
        print(f"epoch {ep + 1:3}/{a.epochs} loss {tot / len(tl):.3f} val mean recall {score:.3f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    report = show(confusion(model, vl, dev), "VALIDATION (bursts from the training days)") + "\n\n" + \
        show(confusion(model, xl, dev), "TEST (whole days never trained on)")
    print("\n" + report)
    (out / "report.txt").write_text(report, encoding="utf-8")

    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 3, IMG, IMG), str(out / "pose_cls.onnx"), opset_version=13,
                      input_names=["input"], output_names=["logits"], do_constant_folding=True)   # fixed 1x3x224x224
    (out / "classes.json").write_text(json.dumps({"classes": CLASSES, "img": IMG, "mean_255": MEAN_255,
                                                  "std_255": STD_255, "input": "RGB uint8, letterboxed, pad 114"}))
    print("wrote", out / "pose_cls.onnx")


if __name__ == "__main__":
    main()
