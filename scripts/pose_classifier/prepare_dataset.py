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
  - rows in "labels" with source "robot" are the robot's own local_label: they
    are ignored everywhere (their dog_visible / dog_count are defaults)
  - left out: label null or cant_tell; dog_visible false or dog_count > 1 in
    the newest "labels" row whose source equals label_by
  - hand review (review.csv, not in the dataset) only for: owner tag (sit /
    lie down / stand; never spin) differs from label, or the newest owner row
    differs from the newest claude row (both giving a posture)
  - counts are printed as frames AND distinct bursts, per day and per dog
  - TEST = whole relay days only (newest first, about --test-frac of the relay
    frames, every selected dog present). Validation = whole relay bursts from
    the other days, plus --extra-val-frac of the existing photos.
  - refuses to build below --min-stand / --min-lie relay frames, --min-days,
    --min-dogs (defaults 300 / 300 / 3 / 2). 3 days is the minimum to run;
    prefer 7 or more before trusting a result.
  "Newest" row = latest created_at / labeled_at / ts if the rows carry one,
  otherwise the last one in the list.

Existing photos (the dogpose_14 set, Pomeranian photos)
  --extra DIR      DIR/{sit,stand,lie,other}/*.jpg|png : pose-labelled dog
                   crops. Train and validation only, never test. Crops of the
                   same source image or video always land in the same split
                   (DIR/sources.csv from --crop-yolo, else the file name).
  --crop-yolo IMAGES LABELS OUT   helper, run once: cuts every dog box of a
                   YOLO-format dataset (the dogpose_14 one) into OUT/unlabelled
                   exactly as the robot's Frame Feed cuts its crops (box padded
                   15 % each side, clamped, long edge 512 px downscale only,
                   JPEG 85) and writes OUT/sources.csv (crop, source image,
                   group). Sort the crops into the four class folders.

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
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from common import CLASSES, DROP_LABELS, LABEL_MAP, TAG_MAP, letterbox

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Same numbers as the robot: services/perception/frame_feed.py (FF_CROP_PAD_FRAC,
# FF_CROP_LONG_EDGE_PX, FF_JPEG_QUALITY). tests/ai/test_pose_classifier_dataset.py
# checks the two functions give the same picture.
CROP_PAD_FRAC, CROP_LONG_EDGE, CROP_JPEG_QUALITY = 0.15, 512, 85


def ff_crop(frame, x, y, w, h):
    """Frame Feed crop. x, y = top-left corner, w, h = size, all fractions of
    the frame. -> BGR crop, or None when the box is empty."""
    fh, fw = frame.shape[:2]
    x1 = (x - CROP_PAD_FRAC * w) * fw
    x2 = (x + w + CROP_PAD_FRAC * w) * fw
    y1 = (y - CROP_PAD_FRAC * h) * fh
    y2 = (y + h + CROP_PAD_FRAC * h) * fh
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(fw, int(round(x2))), min(fh, int(round(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = frame[y1:y2, x1:x2]
    scale = CROP_LONG_EDGE / float(max(crop.shape[:2]))
    if scale < 1.0:
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
    return crop


def source_group(stem):
    """Photos that must stay in one split: frames of one video, or one image.
    'clip3_frame0042' -> 'clip3_frame'; Roboflow names lose their hash first.
    A name that is only a number is its own group."""
    g = re.sub(r"\.rf\.[0-9a-f]+$", "", stem)
    g = re.sub(r"_(jpe?g|png)$", "", g, flags=re.I)
    g2 = re.sub(r"[\s_\-.]*\d+$", "", g)
    return g2 if len(g2) >= 3 else g


def crop_yolo(images, labels, out):
    """YOLO dataset (class cx cy w h ..., normalised) -> one Frame Feed style crop per dog box."""
    dst = Path(out) / "unlabelled"
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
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
        for k, line in enumerate(txt.read_text().splitlines()):
            v = line.split()
            if len(v) < 5:
                continue
            cx, cy, bw, bh = (float(x) for x in v[1:5])
            c = ff_crop(img, cx - bw / 2, cy - bh / 2, bw, bh)
            if c is None or min(c.shape[:2]) < 32:
                continue
            name = f"{img_path.stem}_{k}.jpg"
            cv2.imwrite(str(dst / name), c, [cv2.IMWRITE_JPEG_QUALITY, CROP_JPEG_QUALITY])
            rows.append([name, img_path.name, source_group(img_path.stem)])
    with open(Path(out) / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop", "source_image", "group"])
        w.writerows(rows)
    print(f"wrote {len(rows)} crops from {len({r[2] for r in rows})} source groups to {dst}. "
          f"Check the groups in {Path(out) / 'sources.csv'} (one per video or photo), "
          f"sort the crops into {Path(out)}/sit, stand, lie, other, then pass --extra {out}")


def load_extra(dirs):
    extra = []
    for d in dirs:
        groups = {}
        src = Path(d) / "sources.csv"
        if src.is_file():
            with open(src, newline="", encoding="utf-8") as f:
                groups = {r["crop"]: r["group"] for r in csv.DictReader(f)}
        for c in CLASSES:
            for p in sorted(q for q in (Path(d) / c).glob("*") if q.suffix.lower() in IMG_EXT):
                g = groups.get(p.name) or source_group(re.sub(r"_\d+$", "", p.stem))
                extra.append(dict(id=f"x_{Path(d).name}_{p.stem}", path=str(p), cls=c, day="", dog="",
                                  burst=f"x_{Path(d).name}_{g}", session="", tag="", label=c,
                                  label_by="existing", source="extra"))
    return extra


def split_extra(extra, val_frac, seed):
    """-> (train, val). Whole source groups only; a group holding more than
    half of the photos always stays in train."""
    size = collections.Counter(i["burst"] for i in extra)
    groups = sorted(size)
    random.Random(seed).shuffle(groups)
    val, got = set(), 0
    for g in groups:
        if got >= val_frac * len(extra):
            break
        if size[g] > 0.5 * len(extra):
            continue
        val.add(g); got += size[g]
    return [i for i in extra if i["burst"] not in val], [i for i in extra if i["burst"] in val]


def _newest(rows):
    for k in ("created_at", "labeled_at", "ts"):
        if rows and all(x.get(k) for x in rows):
            return max(rows, key=lambda x: str(x[k]))
    return rows[-1] if rows else None


def _posture(row):
    v = norm(row.get("posture"))
    return LABEL_MAP.get(v) if isinstance(v, str) else None


def judge_row(r, min_confidence=0.0):
    """One labels.jsonl row -> ("keep", class) | ("drop", reason) | ("review", reason)."""
    raw = norm(r.get("label"))
    if raw in DROP_LABELS:
        return "drop", "not labelled / cant_tell"
    if raw not in LABEL_MAP:
        return "drop", f"unknown label '{raw}'"
    cls = LABEL_MAP[raw]
    by = norm(r.get("label_by")) or ""
    # The robot's own rows are what this model replaces: never read them.
    rows = [x for x in (r.get("labels") or []) if isinstance(x, dict) and norm(x.get("source")) != "robot"]
    mine = _newest([x for x in rows if norm(x.get("source")) == by])
    if mine is not None:
        if mine.get("dog_visible") is False:
            return "drop", "dog_visible false"
        if (mine.get("dog_count") or 0) > 1:
            return "drop", "dog_count > 1"
    if by == "claude" and (r.get("label_confidence") or 1.0) < min_confidence:
        return "drop", "Claude label under --min-confidence"
    tag = norm(r.get("tag_text")) or ""
    if tag in TAG_MAP and TAG_MAP[tag] != cls:
        return "review", "owner tag differs from label"
    owner = _newest([x for x in rows if norm(x.get("source")) == "owner"])
    claude = _newest([x for x in rows if norm(x.get("source")) == "claude"])
    if owner is not None and claude is not None and _posture(owner) and _posture(claude) \
            and _posture(owner) != _posture(claude):
        return "review", "owner row differs from newest claude row"
    return "keep", cls


def norm(v):
    return v.strip().lower() if isinstance(v, str) else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop-yolo", nargs=3, metavar=("IMAGES", "LABELS", "OUT"))
    ap.add_argument("--export", help="relay export folder (images/ + labels.jsonl)")
    ap.add_argument("--extra", action="append", default=[], help="folder of pose-labelled dog crops (class sub-folders); train / validation only; repeatable")
    ap.add_argument("--out")
    ap.add_argument("--min-stand", type=int, default=300, help="minimum RELAY stand frames")
    ap.add_argument("--min-lie", type=int, default=300, help="minimum RELAY lie frames")
    ap.add_argument("--min-days", type=int, default=3)
    ap.add_argument("--min-dogs", type=int, default=2)
    ap.add_argument("--min-confidence", type=float, default=0.0, help="leave out Claude labels below this label_confidence")
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--extra-val-frac", type=float, default=0.10, help="share of the existing photos used for validation (whole source groups)")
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
        sid = str(r["sample_id"])
        status, val = judge_row(r, a.min_confidence)
        if status == "drop":
            dropped[val] += 1
            continue
        path = exp / "images" / f"{sid}.jpg"
        if not path.is_file():
            dropped["image file missing"] += 1
            continue
        raw = norm(r.get("label"))
        item = dict(id=sid, path=str(path), cls=LABEL_MAP[raw], day=str(r["day"])[:10], dog=str(r.get("dog_id") or "unknown"),
                    burst=str(r.get("burst_id") or f"single_{sid}"), session=str(r.get("session_id") or ""),
                    tag=norm(r.get("tag_text")) or "", label=raw, label_by=str(r.get("label_by") or ""), source="relay")
        if status == "review":
            review.append({**item, "why": val})      # hand review; neither trained nor tested on
            continue
        keep.append(item)

    extra_train, extra_val = split_extra(load_extra(a.extra), a.extra_val_frac, a.seed)
    extra = extra_train + extra_val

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
        table(extra, f"EXISTING photos from {a.extra} (train and validation only; 'bursts' = source images / videos)")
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
             "val": [i for i in rest if i["burst"] in val_bursts] + extra_val,
             "train": [i for i in rest if i["burst"] not in val_bursts] + extra_train}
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
