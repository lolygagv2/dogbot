#!/usr/bin/env python3
"""
Dataset script for the pose picture classifier (scripts/pose_classifier/
prepare_dataset.py): which relay rows are used, left out or sent to hand
review, the Frame Feed style crop, and the split of existing photos.

No camera, relay or model: rows and pictures are made up here.

    env_new/bin/python tests/ai/test_pose_classifier_dataset.py
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'pose_classifier'))

import prepare_dataset as pd  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {msg}")
    else:
        FAIL += 1
        print(f"  FAIL {msg}")


def row(label='sit', label_by='claude', tag=None, labels=None, conf=0.9):
    return {'sample_id': 's1', 'label': label, 'label_by': label_by, 'label_confidence': conf,
            'day': '2026-12-27', 'tag_text': tag, 'labels': labels or []}


def lab(source, posture, dog_visible=True, dog_count=1):
    return {'source': source, 'model': 'm', 'posture': posture, 'confidence': 0.9,
            'dog_visible': dog_visible, 'dog_count': dog_count}


print("robot rows are ignored")
check(pd.judge_row(row('sit', labels=[lab('claude', 'sit'), lab('robot', 'stand')])) == ('keep', 'sit'),
      "robot row that disagrees: crop stays in the dataset")
check(pd.judge_row(row('down', labels=[lab('robot', 'sit'), lab('claude', 'down')])) == ('keep', 'lie'),
      "robot row first in the list, label 'down' -> lie, kept")
check(pd.judge_row(row('sit', labels=[lab('claude', 'sit'), lab('robot', 'sit', dog_visible=False)])) == ('keep', 'sit'),
      "robot row dog_visible false is not an observation: kept")
check(pd.judge_row(row('sit', labels=[lab('claude', 'sit'), lab('robot', 'sit', dog_count=2)])) == ('keep', 'sit'),
      "robot row dog_count 2 is not an observation: kept")
check(pd.judge_row(row('sit', label_by='owner', labels=[lab('owner', 'sit'), lab('robot', 'lie')])) == ('keep', 'sit'),
      "owner label with a robot row that disagrees: kept")

print("dog_visible / dog_count come from the newest row of label_by")
check(pd.judge_row(row('sit', labels=[lab('claude', 'sit', dog_visible=False)])) == ('drop', 'dog_visible false'),
      "claude row dog_visible false: left out")
check(pd.judge_row(row('sit', labels=[lab('claude', 'sit', dog_count=2)])) == ('drop', 'dog_count > 1'),
      "claude row dog_count 2: left out")
check(pd.judge_row(row('sit', labels=[lab('claude', 'sit', dog_count=2), lab('claude', 'sit', dog_count=1)]))[0] == 'keep',
      "older claude row saw two dogs, newest saw one: kept")
check(pd.judge_row(row('sit', labels=[lab('claude', 'sit', dog_count=1), lab('claude', 'sit', dog_count=2)]))[0] == 'drop',
      "newest claude row saw two dogs: left out")
check(pd.judge_row(row('sit', label_by='owner', labels=[lab('claude', 'sit', dog_count=2), lab('owner', 'sit')]))[0] == 'keep',
      "label_by owner: the claude row's dog_count is not used")
a, b = lab('claude', 'sit', dog_count=2), lab('claude', 'sit', dog_count=1)
a['created_at'], b['created_at'] = '2026-12-28T03:00:00Z', '2026-12-27T03:00:00Z'
check(pd.judge_row(row('sit', labels=[a, b]))[0] == 'drop', "created_at decides which row is newest, not list order")

print("left out")
check(pd.judge_row(row(None))[0] == 'drop', "label null")
check(pd.judge_row(row('cant_tell'))[0] == 'drop', "label cant_tell")
for raw, cls in (('play_bow', 'other'), ('jumping', 'other'), ('moving', 'other'), ('other', 'other'), ('stand', 'stand')):
    check(pd.judge_row(row(raw)) == ('keep', cls), f"label {raw} -> {cls}")

print("hand review")
check(pd.judge_row(row('sit', tag='lie down'))[0] == 'review', "tag 'lie down' but label sit: review")
check(pd.judge_row(row('down', tag='lie down')) == ('keep', 'lie'), "tag 'lie down' and label down agree")
check(pd.judge_row(row('stand', tag='sit'))[0] == 'review', "tag sit but label stand: review")
check(pd.judge_row(row('sit', tag='spin')) == ('keep', 'sit'), "tag spin is never a reason for review")
check(pd.judge_row(row('other', tag='spin')) == ('keep', 'other'), "tag spin with label other: kept")
check(pd.judge_row(row('stand', label_by='owner', labels=[lab('claude', 'sit'), lab('owner', 'stand')]))[0] == 'review',
      "owner row differs from the claude row: review")
check(pd.judge_row(row('stand', label_by='owner',
                       labels=[lab('claude', 'sit'), lab('claude', 'stand'), lab('owner', 'stand')]))[0] == 'keep',
      "owner row agrees with the NEWEST claude row: kept")
check(pd.judge_row(row('sit', labels=[lab('claude', 'stand'), lab('claude', 'sit')]))[0] == 'keep',
      "two claude rows that differ are not a review case")

print("crop is the Frame Feed crop")
from services.perception import frame_feed as ff  # noqa: E402
check((pd.CROP_PAD_FRAC, pd.CROP_LONG_EDGE, pd.CROP_JPEG_QUALITY)
      == (ff.FF_CROP_PAD_FRAC, ff.FF_CROP_LONG_EDGE_PX, ff.FF_JPEG_QUALITY), "same pad, long edge and JPEG quality")
rng = np.random.default_rng(3)
for (fw, fh, x, y, w, h) in ((1280, 720, 0.30, 0.20, 0.25, 0.60), (640, 640, 0.0, 0.5, 0.4, 0.5),
                             (1920, 1080, 0.05, 0.02, 0.9, 0.95), (640, 480, 0.4, 0.4, 0.05, 0.08)):
    frame = rng.integers(0, 255, (fh, fw, 3), dtype=np.uint8)
    ref = cv2.imdecode(np.frombuffer(ff.crop_jpeg(frame, {'x': x, 'y': y, 'w': w, 'h': h}), np.uint8), cv2.IMREAD_COLOR)
    mine = pd.ff_crop(frame, x, y, w, h)
    ok, enc = cv2.imencode('.jpg', mine, [cv2.IMWRITE_JPEG_QUALITY, pd.CROP_JPEG_QUALITY])
    mine = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    check(mine.shape == ref.shape and np.array_equal(mine, ref), f"{fw}x{fh} box {w}x{h}: identical picture {ref.shape[1]}x{ref.shape[0]}")

print("existing photos: one source stays in one split")
check(pd.source_group('clip3_frame0042') == pd.source_group('clip3_frame0977') == 'clip3_frame', "frames of one video share a group")
check(pd.source_group('walk_mp4-0012_jpg.rf.0a1b2c3d4e') == pd.source_group('walk_mp4-0500_jpg.rf.ffee001122'),
      "Roboflow names: hash and frame number removed")
check(pd.source_group('000123') != pd.source_group('000124'), "names that are only numbers are their own groups")
extra = [dict(burst=f"x_d_vid{v}", id=f"{v}_{k}") for v in range(40) for k in range(5)]
tr, va = pd.split_extra(extra, 0.10, 7)
check(len(va) > 0 and not ({i['burst'] for i in tr} & {i['burst'] for i in va}), f"no source in both splits ({len(tr)} train, {len(va)} validation)")
check(abs(len(va) - 20) <= 5, "about 10 % go to validation")
big = [dict(burst="x_d_IMG", id=str(k)) for k in range(90)] + [dict(burst=f"x_d_p{k}", id=f"p{k}") for k in range(10)]
tr, va = pd.split_extra(big, 0.10, 7)
check(all(i['burst'] != 'x_d_IMG' for i in va), "one group holding most photos stays in train")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
