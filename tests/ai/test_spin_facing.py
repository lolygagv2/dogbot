#!/usr/bin/env python3
"""
Spin judged by facing (services/ai/spin_facing.py): the crop, the box rules
(old box, too close, two dogs), the rule's pass, LIVE / practice / off in
Coach, and the notes. No chip and no camera: a fake model gives the facing.

    env_new/bin/python tests/ai/test_spin_facing.py
"""
import csv
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from services.ai import spin_facing as sf  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {msg}")
    else:
        FAIL += 1
        print(f"  FAIL {msg}")


T0 = 1_800_000_000.0
FRAME = np.zeros((640, 640, 3), dtype=np.uint8)
BOX = {'x': 0.4, 'y': 0.4, 'w': 0.2, 'h': 0.3, 'conf': 0.9}


class Fake:
    """Facing by picture number: angles[i] degrees (None = chip gives nothing)."""

    def __init__(self, angles, length=0.9):
        self.angles, self.length, self.n, self.shapes = list(angles), length, 0, []

    def __call__(self, x):
        self.shapes.append(x.shape)
        a = self.angles[min(self.n, len(self.angles) - 1)]
        self.n += 1
        if a is None:
            return None
        return self.length * math.sin(math.radians(a)), self.length * math.cos(math.radians(a))


def run(angles, mode='live', box=BOX, dogs=1, box_every=3, watch_at=0.5, length=0.9, box_until=None, tmp=None):
    """15 pictures a second; the detector answers every `box_every` pictures
    (its box is from the frame before)."""
    tmp = tmp or Path(tempfile.mkdtemp())
    fake = Fake(angles, length)
    s = sf.SpinFacing(infer_fn=fake, mode_fn=lambda: mode, threaded=False, notes_root=tmp)
    s.begin_cue('d', 'Dog', 1, clip_dir=tmp / 'clip', now=T0)
    for i in range(len(angles)):
        t = T0 + i / 15.0
        if t - T0 >= watch_at:
            s.mark_watching(T0 + watch_at)
        if box is not None and i % box_every == 0 and (box_until is None or i < box_until):
            s.set_box(box, dogs, t - 1 / 30.0, int((t - 1 / 30.0) * 1e9))
        s.offer(FRAME, t, int(t * 1e9), rotated=True)
    return s, fake, tmp


print("crop")
x = sf.crop_input(FRAME, BOX, widen=False)
check(x.shape == (224, 224, 3) and x.dtype == np.uint8, "input is 224 x 224 x 3 uint8")
f = np.zeros((640, 640, 3), dtype=np.uint8)
f[:, :, 0] = 255                                           # blue in BGR
check(tuple(sf.crop_input(f, BOX, False)[112, 112]) == (0, 0, 255), "BGR frame becomes RGB")
g = np.zeros((640, 640, 3), dtype=np.uint8)
g[:, 222:226] = 255                                        # a line left of the box + its 15 % margin (237)
plain, wide = sf.crop_input(g, BOX, False), sf.crop_input(g, BOX, True)
check(plain.max(axis=2)[112].max() < 200 and wide.max(axis=2)[112].max() == 255,
      "a box from an earlier frame is cut 1.3 times wider (then the 15 % margin)")
check(sf.facing_name(0) == 'front' and sf.facing_name(92) == 'left' and sf.facing_name(180) == 'back'
      and sf.facing_name(275) == 'right' and sf.facing_name(350) == 'front', "facing names: 0 front, 90 left, 180 back, 270 right")

print("the rule")
turn = [0] * 10 + [i * 24 for i in range(16)] + [0] * 10      # one full turn in about 1 s
s, fake, tmp = run(turn)
check(s.live_verdict() == (True, 0.90), "live: a full turn passes")
done = s.end_cue('success', 0.9, 'spin', now=T0 + 3)
check(len(done['new_rule']['all_passes']) == 1 and done['new_rule']['first_pass']['kind'] == 'turn',
      "one spin is counted once")
check(done['decided_by'] == 'spin_rule_v3' and done['mode'] == 'live', "the notes say the new rule decided")
check(13 <= done['pictures_per_second'] <= 16, f"pictures a second in the notes ({done['pictures_per_second']})")
rows = list(csv.DictReader(open(tmp / 'clip' / 'facing.csv')))
check(len(rows) == len(turn) and (tmp / 'clip' / 'spin.json').is_file() and any(r['event'] == 'turn' for r in rows),
      "facing.csv has every picture and the pass; spin.json is written")
check(all(r['own_box'] == '0' and abs(float(r['box_age_s']) - (1 / 30 + (int(r['picture']) % 3) / 15)) < 0.01 for r in rows),
      "box age is counted from the frame the detector looked at")
check((tmp / 'spin_cues.jsonl').is_file(), "one summary line per cue")

s, fake, tmp = run([90 + (i % 3) * 5 for i in range(60)])
check(s.live_verdict() == (False, 0.0), "standing side-on: no pass")
s, fake, tmp = run([0] * 20 + [40] * 10 + [0] * 20 + [-40] * 10)
check(s.live_verdict() == (False, 0.0), "looking left and right: no pass")
s, fake, tmp = run(turn, box={'x': 0.1, 'y': 0.1, 'w': 0.7, 'h': 0.5, 'conf': 0.9})
check(s.live_verdict() == (False, 0.0) and fake.n == 0, "too close: never, and the chip is not asked")
s, fake, tmp = run(turn, dogs=2)
check(s.live_verdict() == (False, 0.0) and fake.n == 0, "two dogs: never")
s, fake, tmp = run(turn, box=None)
check(s.live_verdict() == (False, 0.0) and fake.n == 0, "no box: nothing is judged")
s, fake, tmp = run(turn, box_until=1)
check(s.live_verdict() == (False, 0.0) and 6 <= fake.n <= 8, "a box older than 0.5 s is not used")
s, fake, tmp = run(turn, length=0.2)
check(s.live_verdict() == (False, 0.0), "unsure pictures (length under 0.3) are ignored")
s, fake, tmp = run(turn, watch_at=5.0)
d = s.end_cue('timeout', now=T0 + 6)
check(len(d['new_rule']['all_passes']) == 1 and not d['new_rule']['passed_while_watching'],
      "a turn while the cue is still being spoken is noted but is not a pass")
s, fake, tmp = run([None] * 30)
check(s.live_verdict() is None, "live, chip gives no answers: the old rule decides")

print("modes")
s, fake, tmp = run(turn, mode='practice')
check(s.live_verdict() is None, "practice: no verdict, the old rule decides")
d = s.end_cue('timeout', now=T0 + 3)
check(d['decided_by'] == 'old rule' and d['new_rule']['passed_while_watching'], "practice: the notes say the new rule would have passed")
s = sf.SpinFacing(infer_fn=Fake([0]), mode_fn=lambda: 'off', threaded=False, notes_root=tmp)
check(s.begin_cue('d', 'Dog', 1, now=T0) is None and not s.active, "off: nothing runs")

print("Coach engine")
from core.behavior_interpreter import TrickCheckResult  # noqa: E402
import orchestrators.coaching_engine as ce  # noqa: E402
eng = ce.CoachingEngine.__new__(ce.CoachingEngine)
eng.current_session = SimpleNamespace(trick_requested='spin', dog_id='d', dog_name='n', attempt=1)
s, fake, tmp = run(turn)
sf._instance = s
r = TrickCheckResult(completed=False, behavior_detected=None, confidence=0.0)
eng._spin_apply('spin', r)
check(r.completed and r.behavior_detected == 'spin' and r.confidence == 0.90, "live: the new rule's pass is the result")
d = s.end_cue('success', 0.9, 'spin', now=T0 + 3)
check(d['old_rule']['would_pass'] is False, "the notes say the old rule had not passed")
s, fake, tmp = run([90] * 40)
sf._instance = s
r = TrickCheckResult(completed=True, behavior_detected='spin', confidence=0.8)
eng._spin_apply('spin', r)
d = s.end_cue('timeout', now=T0 + 3)
check(not r.completed and d['old_rule']['would_pass'] is True and d['old_rule']['confidence'] == 0.8,
      "live: no turn, the old rule's pass does not count but is noted")
s, fake, tmp = run([90] * 40, mode='practice')
sf._instance = s
r = TrickCheckResult(completed=True, behavior_detected='spin', confidence=0.8)
eng._spin_apply('spin', r)
check(r.completed and r.confidence == 0.8, "practice: the old rule's result is left alone")
s.end_cue('success', now=T0 + 3)
s, fake, tmp = run(turn)
sf._instance = s
r = TrickCheckResult(completed=True, behavior_detected='sit', confidence=0.8)
eng._spin_apply('sit', r)
check(r.completed and r.behavior_detected == 'sit', "other tricks are not touched")
r = TrickCheckResult(completed=False, blocked='two_dogs')
eng._spin_apply('spin', r)
check(r.completed is False, "live: two dogs in view still blocks a pass")
sf._instance = None

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
