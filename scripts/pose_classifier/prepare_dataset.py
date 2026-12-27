#!/usr/bin/env python3
"""Step 1 (training PC): relay export (+ optional existing dog photos) ->
train / val / test folders.

Relay export layout: images/<sample_id>.jpg + labels.jsonl, one JSON object
per crop with (names as the relay gave them, 2026-12-27):
  label (posture: owner's review if any, else Claude; null = not labelled),
  label_by, label_confidence, session_id, day (the dog's local date),
  captured_at, burst_id, burst_seq, tag_text, reason, mode, cue, dog_id (the
  dog SELECTED in the app, not a recognised dog), ir_mode, light_level,
  local_label, local_conf, label_source (describes the robot's local_label),
  labels (every label row, with dog_visible, dog_count, signals).

Rules
  - "down" (label) and "lie down" (tag_text) both mean lie; play_bow, jumping,
    moving, other -> other
  - left out: label null or cant_tell, dog_visible false, dog_count > 1
  - owner tag and label disagree, or two label rows disagree -> review.csv,
    not in the dataset (owner tags do not win automatically)
  - counts are printed as frames AND distinct bursts, per day and per dog
  - TEST = whole relay days only (newest first, about --test-frac of the relay
    frames, every selected dog present). Validation = whole relay bursts from
    the other days. Existing photos (--extra) go to TRAIN only.
  - refuses to build below --min-stand / --min-lie relay frames, --min-days,
    --min-dogs (defaults 300 / 300 / 3 / 2). 3 days is the minimum to run;
    prefer 7 or more before trusting a result.

Existing photos (the dogpose_14 set, Pomeranian photos)
  --extra DIR      DIR/{sit,stand,lie,other}/*.jpg|png : pose-labelled dog
                   crops. Train only.
  --crop-yolo IMAGES LABELS OUT   helper, run once: cuts every dog box of a
                   YOLO-format dataset (the dogpose_14 one) into OUT/unlabelled
                   as crops (15 % margin, like the robot's), ready to be sorted
                   into the four class folders. Does nothing else.

Usage (PowerShell):
  python prepare_dataset.py --export D:\\wimz\\relay_export --out D:\\wimz\\pose_ds
  python prepare_dataset.py --export D:\\wimz\\relay_export --extra D:\\wimz\\dog_crops --min-stand 150 --min-lie 150 --out D:\\wimz\\pose_ds
  python prepare_dataset.py --crop-yolo D:\\dogpose\\images D:\\dogpose\\labels D:\\wimz\\dog_crops
"""
import argparse
import collections
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from common import CLASSES, DROP_LABELS, LABEL_MAP, TAG_MAP, letterbox

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CROP_PAD_FRAC, CROP_LONG_EDGE = 0.15, 512        # same as the robot's Frame Feed crops


def crop_yolo(images, labels, out):
    """YOLO dataset (class cx cy w h ..., normalised) -> one crop per dog box."""
    dst = Path(out) / "unlabelled"
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for img_path in sorted(p for p in Path(images).rglob("*") if p.suffix.lower() in IMG_EXT):
        txt = Path(labels) / (img_path.stem + ".txt")
        if not txt.is_file():
            cands = list(Path(labels).rglob(img_path.stem + ".txt"))
            if not cands:
                continue
            txt = cands[0]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for k, line in enumerate(txt.read_text().splitlines()):
            v = line.split()
            if len(v) < 5:
                continue
            cx, cy, bw, bh = (float(x) for x in v[1:5])
            px, py = bw * w * CROP_PAD_FRAC, bh * h * CROP_PAD_FRAC
            x1, y1 = int(max(0, (cx - bw / 2) * w - px)), int(max(0, (cy - bh / 2) * h - py))
            x2, y2 = int(min(w, (cx + bw / 2) * w + px)), int(min(h, (cy + bh / 2) * h + py))
            if x2 - x1 < 32 or y2 - y1 < 32:
                continue
            c = img[y1:y2, x1:x2]
            s = CROP_LONG_EDGE / max(c.shape[:2])
            if s < 1:
                c = cv2.resize(c, (round(c.shape[1] * s), round(c.shape[0] * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst / f"{img_path.stem}_{k}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 90])
            n += 1
    print(f"wrote {n} crops to {dst}. Sort them into {Path(out)}/sit, stand, lie, other, then pass --extra {out}")


def norm(v):
    return v.strip().lower() if isinstance(v, str) else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop-yolo", nargs=3, metavar=("IMAGES", "LABELS", "OUT"))
    ap.add_argument("--export", help="relay export folder (images/ + labels.jsonl)")
    ap.add_argument("--extra", action="append", default=[], help="folder of pose-labelled dog crops (class sub-folders); train only; repeatable")
    ap.add_argument("--out")
    ap.add_argument("--min-stand", type=int, default=300, help="minimum RELAY stand frames")
    ap.add_argument("--min-lie", type=int, default=300, help="minimum RELAY lie frames")
    ap.add_argument("--min-days", type=int, default=3)
    ap.add_argument("--min-dogs", type=int, default=2)
    ap.add_argument("--min-confidence", type=float, default=0.0, help="leave out Claude labels below this label_confidence")
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--calib", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--force", action="store_true", help="build even below the minimums (dry run only)")
    a = ap.parse_args()
    if a.crop_yolo:
        return crop_yolo(*a.crop_yolo)
    if not a.export or not a.out:
        ap.error("--export and --out are required")

    exp, out = Path(a.export), Path(a.out)
    rows = [json.loads(l) for l in (exp / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        sys.exit("labels.jsonl is empty")
    print(f"{len(rows)} relay rows; fields in the first row: {sorted(rows[0].keys())}")
    for need in ("sample_id", "label", "day"):
        if need not in rows[0]:
            sys.exit(f"field '{need}' is not in labels.jsonl: the export format has changed, fix the names in this script.")

    keep, review, dropped = [], [], collections.Counter()
    for r in rows:
        sid, raw = str(r["sample_id"]), norm(r.get("label"))
        if raw in DROP_LABELS:
            dropped["not labelled / cant_tell"] += 1
            continue
        if raw not in LABEL_MAP:
            dropped[f"unknown label '{raw}'"] += 1
            continue
        label_rows = [x for x in (r.get("labels") or []) if isinstance(x, dict)]
        if any(x.get("dog_visible") is False for x in label_rows):
            dropped["dog_visible false"] += 1
            continue
        if any((x.get("dog_count") or 0) > 1 for x in label_rows):
            dropped["dog_count > 1"] += 1
            continue
        if r.get("label_by") == "claude" and (r.get("label_confidence") or 1.0) < a.min_confidence:
            dropped["Claude label under --min-confidence"] += 1
            continue
        path = exp / "images" / f"{sid}.jpg"
        if not path.is_file():
            dropped["image file missing"] += 1
            continue
        cls, tag = LABEL_MAP[raw], norm(r.get("tag_text")) or ""
        item = dict(id=sid, path=str(path), cls=cls, day=str(r["day"])[:10], dog=str(r.get("dog_id") or "unknown"),
                    burst=str(r.get("burst_id") or f"single_{sid}"), session=str(r.get("session_id") or ""),
                    tag=tag, label=raw, label_by=str(r.get("label_by") or ""), source="relay")
        # Every posture any label row gives (owner review and Claude may both be there).
        others = {LABEL_MAP[norm(x.get(k))] for x in label_rows for k in ("label", "posture")
                  if norm(x.get(k)) in LABEL_MAP}
        why = None
        if tag in TAG_MAP and TAG_MAP[tag] != cls:
            why = "owner tag differs from label"
        elif others - {cls}:
            why = "label rows differ"
        if why:
            review.append({**item, "why": why})      # hand review; neither trained nor tested on
            continue
        keep.append(item)

    extra = []
    for d in a.extra:
        for c in CLASSES:
            for p in sorted(q for q in (Path(d) / c).glob("*") if q.suffix.lower() in IMG_EXT):
                extra.append(dict(id=f"x_{Path(d).name}_{p.stem}", path=str(p), cls=c, day="", dog="", burst=f"x_{p.stem}",
                                  session="", tag="", label=c, label_by="existing", source="extra"))

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "file", "why", "owner_tag", "label", "label_by", "burst", "day"])
        for i in review:
            w.writerow([i["id"], i["path"], i["why"], i["tag"], i["label"], i["label_by"], i["burst"], i["day"]])

    def table(items, title):
        print(f"\n{title}")
        print(f"{'class':8}{'frames':>8}{'bursts':>8}{'days':>6}{'dogs':>6}")
        for c in CLASSES:
            s = [i for i in items if i["cls"] == c]
            print(f"{c:8}{len(s):>8}{len({i['burst'] for i in s}):>8}{len({i['day'] for i in s if i['day']}):>6}"
                  f"{len({i['dog'] for i in s if i['dog']}):>6}")

    table(keep, "RELAY crops that can be used (dogs = dog selected in the app)")
    if extra:
        table(extra, f"EXISTING photos from {a.extra} (train only)")
    print(f"\nleft out: {dict(dropped)}; sent to hand review (review.csv): {len(review)}")
    n = collections.Counter(i["cls"] for i in keep)
    days = sorted({i["day"] for i in keep})
    dogs = {i["dog"] for i in keep} - {"unknown"}
    problems = []
    if n["stand"] < a.min_stand: problems.append(f"relay stand {n['stand']} < {a.min_stand}")
    if n["lie"] < a.min_lie: problems.append(f"relay lie {n['lie']} < {a.min_lie}")
    if len(days) < a.min_days: problems.append(f"{len(days)} day(s) < {a.min_days}")
    if len(dogs) < a.min_dogs: problems.append(f"{len(dogs)} selected dog(s) < {a.min_dogs}")
    if problems:
        print("\nNOT ENOUGH DATA YET: " + "; ".join(problems))
        if not a.force:
            sys.exit(2)
        print("--force given: building anyway. Do not trust a model trained on this.")
    if len(days) < 7:
        print(f"\nNOTE: {len(days)} relay day(s). Prefer 7 or more before trusting a result.")

    # Test = whole relay days, newest first, until about test_frac of the relay frames and every dog is in it.
    per_day = collections.Counter(i["day"] for i in keep)
    test_days, got = [], 0
    for d in reversed(days):
        if len(test_days) >= max(1, len(days) - 1):
            break                                    # always leave at least one relay day to train on
        test_days.append(d); got += per_day[d]
        if got >= a.test_frac * len(keep) and {i["dog"] for i in keep if i["day"] in test_days} >= dogs:
            break
    rest = [i for i in keep if i["day"] not in test_days]
    bursts = sorted({i["burst"] for i in rest})
    random.Random(a.seed).shuffle(bursts)
    val_bursts, got = set(), 0
    for b in bursts:                                 # whole bursts: burst frames are near duplicates
        if got >= a.val_frac * len(rest):
            break
        val_bursts.add(b); got += sum(1 for i in rest if i["burst"] == b)
    split = {"test": [i for i in keep if i["day"] in test_days],
             "val": [i for i in rest if i["burst"] in val_bursts],
             "train": [i for i in rest if i["burst"] not in val_bursts] + extra}
    print(f"\ntest days (whole relay days): {test_days}")
    for name in ("train", "val", "test"):
        table(split[name], f"{name}: {len(split[name])} crops")
        missing = [c for c in CLASSES if not any(i["cls"] == c for i in split[name])]
        if missing:
            print(f"   WARNING: no {missing} in {name}")

    calib, manifest = [], []
    for name, items in split.items():
        for i in items:
            img = cv2.imread(i["path"])
            if img is None:
                continue
            lb = letterbox(img)
            dst = out / name / i["cls"] / f"{i['id']}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), lb, [cv2.IMWRITE_JPEG_QUALITY, 95])
            manifest.append({**i, "split": name, "out": str(dst)})
            if name == "train" and i["source"] == "relay":
                calib.append(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB))      # calibrate on the robot's own pictures
    random.Random(a.seed).shuffle(calib)
    np.save(out / "calib.npy", np.stack(calib[:a.calib]).astype(np.uint8))
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    print(f"\nwrote {out} (calib.npy: {min(len(calib), a.calib)} relay train crops, uint8 RGB)")


if __name__ == "__main__":
    main()
