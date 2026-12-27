#!/usr/bin/env python3
"""Step 1 (training PC): relay export -> train / val / test folders.

Input: the relay export folder: JPEG crops plus labels.jsonl (one JSON object
per crop). Field names are options because the export format is the relay's;
the defaults are the Frame Feed names. The script prints the fields it found
and stops with a clear message if one it needs is missing.

What it does
  - maps relay labels to sit / stand / lie / other (cant_tell left out)
  - sends every crop whose owner tag and label disagree to review.csv and
    keeps it out of the dataset (owner tags do not win automatically)
  - counts frames AND distinct bursts per class, per day and per dog
  - refuses to build unless there are at least 300 stand and 300 lie frames,
    from several days and both dogs (--force overrides, for a dry run)
  - test set = whole days (the newest ones, about 20 % of the frames, both
    dogs present); validation = whole bursts from the remaining days
  - writes 224x224 letterboxed JPEGs: out/{train,val,test}/{class}/..., and
    out/calib.npy (uint8 RGB) for the Hailo compiler

Usage (PowerShell):
  python prepare_dataset.py --export D:\\wimz\\relay_export --out D:\\wimz\\pose_ds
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

MIN_STAND, MIN_LIE, MIN_DAYS, MIN_DOGS = 300, 300, 3, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="relay export folder (JPEGs + labels.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels-file", default="labels.jsonl")
    ap.add_argument("--f-id", default="sample_id")
    ap.add_argument("--f-file", default="file", help="field with the JPEG name; falls back to <sample_id>.jpg")
    ap.add_argument("--f-label", default="label", help="the nightly Claude label")
    ap.add_argument("--f-tag", default="tag_text")
    ap.add_argument("--f-burst", default="burst_id")
    ap.add_argument("--f-time", default="captured_at")
    ap.add_argument("--f-dog", default="dog_id")
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--calib", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--force", action="store_true", help="build even below the minimum counts (dry run only)")
    a = ap.parse_args()

    exp, out = Path(a.export), Path(a.out)
    rows = [json.loads(l) for l in (exp / a.labels_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        sys.exit("labels file is empty")
    print(f"{len(rows)} rows; fields in the first row: {sorted(rows[0].keys())}")
    for need in (a.f_id, a.f_label, a.f_time):
        if need not in rows[0]:
            sys.exit(f"field '{need}' is not in the export. Pass the right name with the --f-... options.")
    files = {p.stem: p for p in exp.rglob("*.jpg")}

    keep, review, dropped = [], [], collections.Counter()
    for r in rows:
        sid, raw = str(r[a.f_id]), r.get(a.f_label)
        raw = raw.strip().lower() if isinstance(raw, str) else raw
        if raw in DROP_LABELS:
            dropped["cant_tell or no label"] += 1
            continue
        if raw not in LABEL_MAP:
            dropped[f"unknown label '{raw}'"] += 1
            continue
        cls = LABEL_MAP[raw]
        path = exp / str(r[a.f_file]) if r.get(a.f_file) else files.get(sid)
        if path is None or not Path(path).is_file():
            dropped["image file missing"] += 1
            continue
        tag = str(r.get(a.f_tag) or "").strip().lower()
        day = str(r[a.f_time])[:10]
        item = dict(id=sid, path=str(path), cls=cls, day=day, dog=str(r.get(a.f_dog) or "unknown"),
                    burst=str(r.get(a.f_burst) or f"single_{sid}"), tag=tag, label=raw)
        if tag in TAG_MAP and TAG_MAP[tag] != cls:
            review.append(item)                      # hand review; not trained on, not tested on
            continue
        keep.append(item)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "file", "owner_tag", "relay_label", "burst", "day"])
        for i in review:
            w.writerow([i["id"], i["path"], i["tag"], i["label"], i["burst"], i["day"]])

    def table(items, title):
        print(f"\n{title}")
        print(f"{'class':8}{'frames':>8}{'bursts':>8}{'days':>6}{'dogs':>6}")
        for c in CLASSES:
            s = [i for i in items if i["cls"] == c]
            print(f"{c:8}{len(s):>8}{len({i['burst'] for i in s}):>8}{len({i['day'] for i in s}):>6}{len({i['dog'] for i in s}):>6}")

    table(keep, "Usable crops (tag and label agree, or no pose tag)")
    print(f"\nleft out: {dict(dropped)}; sent to hand review (review.csv): {len(review)}")
    n = collections.Counter(i["cls"] for i in keep)
    days = sorted({i["day"] for i in keep})
    dogs = {i["dog"] for i in keep} - {"unknown"}
    problems = []
    if n["stand"] < MIN_STAND: problems.append(f"stand {n['stand']} < {MIN_STAND}")
    if n["lie"] < MIN_LIE: problems.append(f"lie {n['lie']} < {MIN_LIE}")
    if len(days) < MIN_DAYS: problems.append(f"{len(days)} day(s) < {MIN_DAYS}")
    if len(dogs) < MIN_DOGS: problems.append(f"{len(dogs)} dog(s) < {MIN_DOGS}")
    if problems:
        print("\nNOT ENOUGH DATA YET: " + "; ".join(problems))
        if not a.force:
            sys.exit(2)
        print("--force given: building anyway. Do not trust a model trained on this.")

    # Test = whole days, newest first, until about test_frac of the frames and every dog is in it.
    per_day = collections.Counter(i["day"] for i in keep)
    test_days, got = [], 0
    for d in reversed(days):
        if len(test_days) >= max(1, len(days) - 1):
            break                                    # always leave at least one day to train on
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
             "train": [i for i in rest if i["burst"] not in val_bursts]}
    print(f"\ntest days (whole days): {test_days}")
    for name in ("train", "val", "test"):
        table(split[name], f"{name}: {len(split[name])} crops")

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
            if name == "train":
                calib.append(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB))
    random.Random(a.seed).shuffle(calib)
    np.save(out / "calib.npy", np.stack(calib[:a.calib]).astype(np.uint8))
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    print(f"\nwrote {out} (calib.npy: {min(len(calib), a.calib)} train crops, uint8 RGB)")


if __name__ == "__main__":
    main()
