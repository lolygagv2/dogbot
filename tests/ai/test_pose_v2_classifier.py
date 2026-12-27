#!/usr/bin/env python3
"""
Coach picture classifier (services/ai/pose_v2.py): the letterbox from
spec.json, the 4-of-6 vote, PRACTICE never deciding, LIVE deciding sit and
lie down only, and the notes written for each cue.

No chip, camera or coach: the model is a fake function and frames are made up.

    env_new/bin/python tests/ai/test_pose_v2_classifier.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from services.ai import pose_v2 as pv  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {msg}")
    else:
        FAIL += 1
        print(f"  FAIL {msg}")


def raw_for(cls, conf):
    """4 raw scores whose softmax gives `cls` at about `conf`."""
    other = (1.0 - conf) / 3.0
    p = [other] * 4
    p[pv.CLASSES.index(cls)] = conf
    return np.log(np.array(p, dtype=np.float32))


class Fake:
    """A scripted model: answers in order, then repeats the last one."""
    def __init__(self, answers):
        self.answers, self.calls, self.inputs = list(answers), 0, []

    def __call__(self, x):
        self.inputs.append(x)
        a = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return None if a is None else raw_for(*a)


def dog(x1=200, y1=150, x2=420, y2=500, conf=0.9):
    return SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf)


FRAME = np.random.default_rng(1).integers(0, 255, (640, 640, 3), dtype=np.uint8)
T0 = 1_800_000_000.0
MODEL = 'v4'


def run_cue(answers, mode='practice', trick='sit', required='sit', dogs=None, n=None, spoken=2):
    """One cue: `spoken` pictures while the cue is spoken, the rest while watching."""
    tmp = Path(tempfile.mkdtemp())
    fake = Fake(answers)
    p = pv.PoseV2(infer_fn=fake, notes_dir=tmp, mode_fn=lambda: mode, threaded=False, model_fn=lambda: MODEL)
    p.begin_cue(trick, 'd1', 'Bezik', 1, required, now=T0)
    n = n if n is not None else len(answers)
    for i in range(n):
        if i == spoken:
            p.mark_watching(now=T0 + i * 0.2 - 0.01)
        p.offer(FRAME, dogs if dogs is not None else [dog()], (640, 640), wall=T0 + i * 0.2)
    return p, fake, tmp


print("letterbox (spec.json)")
x = pv.letterbox_rgb(np.full((100, 200, 3), 200, np.uint8))
check(x.shape == (224, 224, 3) and x.dtype == np.uint8, "224 x 224 x 3 uint8")
check((x[:56] == 114).all() and (x[168:] == 114).all() and (x[56:168] == 200).all(),
      "wide crop: 112 rows of picture centred, grey 114 above and below")
x = pv.letterbox_rgb(np.full((301, 100, 3), 50, np.uint8))
check((x[:, :75] == 114).all() and (x[:, 75:149] == 50).all() and (x[:, 149:] == 114).all(),
      "tall crop: width round(100 * 224 / 301) = 74, left = (224 - 74) // 2 = 75")
x = pv.letterbox_rgb(np.full((50, 60, 3), 9, np.uint8))
check((x[18:205, :] == 9).all() and (x[17, 0] == 114).all() and (x[205, 0] == 114).all(), "small crop is enlarged to fill the long side")
p_ = pv.softmax([0.0, 4.0, 0.0, 0.0])
check(abs(p_.sum() - 1) < 1e-9 and int(p_.argmax()) == 1 and abs(p_[1] - 0.948) < 0.001, "plain softmax, no temperature")
check(pv.CLASSES == ('sit', 'upright', 'lie', 'other'), "class order 0 sit, 1 upright, 2 lie, 3 other")

print("vote: at least 4 of the last 6 at the threshold")
S = lambda a, c, ph='watching': {'answer': a, 'confidence': c, 'phase': ph, 't_rel': 0.0}  # noqa: E731
check(pv.vote([S('sit', .9)] * 4, 'sit', .8)['passed'], "4 sits in a row pass")
check(not pv.vote([S('sit', .9)] * 3, 'sit', .8)['passed'], "3 sits do not")
check(pv.vote([S('sit', .9), S('upright', .9), S('sit', .9), S('other', .5), S('sit', .9), S('sit', .9)], 'sit', .8)['passed'],
      "4 of 6 with two other answers between pass")
check(not pv.vote([S('sit', .9), S('sit', .9), S('sit', .9), S('upright', .9), S('upright', .9), S('upright', .9), S('sit', .9)],
                  'sit', .8)['passed'], "3, then 3 others, then 1: never 4 inside any 6")
check(not pv.vote([S('sit', .75)] * 6, 'sit', .8)['passed'] and pv.vote([S('sit', .75)] * 6, 'sit', .7)['passed'],
      "0.75 answers: fail at 0.8, pass at 0.7")
check(not pv.vote([S('sit', .9, 'cue_spoken')] * 6, 'sit', .8)['passed'], "pictures taken while the cue is spoken do not count")
check(not pv.vote([S('lie', .95)] * 6, 'sit', .8)['passed'], "the wrong pose never passes")
check(not pv.vote([S('sit', .95)] * 6, None, .8)['passed'], "a trick with no pose class never passes")

print("PRACTICE: notes only")
p, fake, tmp = run_cue([('sit', .95)] * 10)
check(p.live_verdict() is None, "practice: no verdict, the rules decide")
s = p.end_cue('timeout', None, 'stand', now=T0 + 3)
check(s['mode'] == 'practice' and s['decided_by'] == 'rules', "decided by the rules")
check(s['rules'] == {'result': 'timeout', 'confidence': None, 'behavior': 'stand'}, "what the rules decided is recorded")
check(s['v2_would_pass'] == {'0.8': True, '0.7': True}, "what v2 would have decided at 0.8 and 0.7 is recorded")
check(s['pictures'] == 10 and s['pictures_while_watching'] == 8, "10 pictures, 8 of them while watching")
folder = Path(s['folder'])
cue = json.loads((folder / 'cue.json').read_text())
check(len(list(folder.glob('*.jpg'))) == 10 and len(cue['samples']) == 10, "every picture is saved next to cue.json")
one = cue['samples'][3]
check(set(one['scores']) == set(pv.CLASSES) and set(one['raw']) == set(pv.CLASSES) and abs(sum(one['scores'].values()) - 1) < 1e-3,
      "all 4 scores (raw and after softmax) saved per picture")
check(cue['dog_name'] == 'Bezik' and cue['trick'] == 'sit' and cue['time'].startswith('2027-01-15'), "time, dog and trick saved")
check(len((tmp / 'cues.jsonl').read_text().splitlines()) == 1, "one summary line in cues.jsonl")
check(fake.inputs[0].shape == (224, 224, 3) and fake.inputs[0].dtype == np.uint8, "the model is given 224 x 224 x 3 uint8")
from services.perception.frame_feed import crop_jpeg  # noqa: E402
ref = crop_jpeg(FRAME, {'x': 200 / 640, 'y': 150 / 640, 'w': 220 / 640, 'h': 350 / 640})
check((folder / '000.jpg').read_bytes() == ref, "the saved picture is Frame Feed's crop (15 % margin, clipped), byte for byte")
check(np.array_equal(fake.inputs[0], pv.jpeg_to_input(ref)), "and the model saw exactly that picture, letterboxed")

p, fake, tmp = run_cue([('sit', .75)] * 10)
s = p.end_cue('success', 0.78, 'sit', now=T0 + 3)
check(s['v2_would_pass'] == {'0.8': False, '0.7': True}, "0.75 answers: would fail at 0.8, pass at 0.7")
p, fake, tmp = run_cue([('upright', .9)] * 10, trick='spin', required='spin')
s = p.end_cue('timeout', now=T0 + 3)
check(s['target_class'] is None and s['v2_would_pass'] is None and s['pictures'] == 10, "spin: pictures and scores noted, no verdict")

print("too close / cut off / no dog")
p, fake, tmp = run_cue([('sit', .9)] * 4, dogs=[dog(x1=0, y1=100, x2=300, y2=640)])
s = p.end_cue('wrong_pose', now=T0 + 2)
cue = json.loads((Path(s['folder']) / 'cue.json').read_text())
check(s['cut_off'] == 4 and cue['samples'][0]['cut_edges'] == ['left', 'bottom'] and s['too_close'] == 0, "box on the left and bottom edges: cut off noted")
p, fake, tmp = run_cue([('other', .9)] * 4, dogs=[dog(x1=20, y1=20, x2=600, y2=620)])
s = p.end_cue('wrong_pose', now=T0 + 2)
check(s['too_close'] == 4, "box over 85 % of the frame: too close noted")
p, fake, tmp = run_cue([('sit', .9)] * 4, dogs=[])
s = p.end_cue('no_dog', now=T0 + 2)
check(s['frames_no_dog'] == 4 and s['pictures'] == 0 and fake.calls == 0, "no dog: noted, model not run")
p, fake, tmp = run_cue([('sit', .9)] * 4, dogs=[dog(), dog(x1=10, x2=100, conf=0.5)])
s = p.end_cue('timeout', now=T0 + 2)
check(s['two_dogs'] == 4 and s['pictures'] == 4, "two dogs: noted, the surer box is used")

print("pace")
p = pv.PoseV2(infer_fn=Fake([('sit', .9)]), notes_dir=Path(tempfile.mkdtemp()), mode_fn=lambda: 'practice', threaded=False, model_fn=lambda: MODEL)
p.begin_cue('sit', 'd', 'n', 1, 'sit', now=T0)
for i in range(30):                                   # detector at 10 frames a second for 3 s
    p.offer(FRAME, [dog()], (640, 640), wall=T0 + i * 0.1)
s = p.end_cue('timeout', now=T0 + 3)
check(14 <= s['pictures'] <= 16, f"10 frames a second offered -> about 5 pictures a second ({s['pictures']} in 3 s)")
p.offer(FRAME, [dog()], (640, 640), wall=T0 + 4)
check(p._cue is None, "after the cue is judged nothing more is taken")

print("LIVE: decides sit and lie down only")
p, fake, tmp = run_cue([('sit', .95)] * 3, mode='live')
check(p.live_verdict() == (False, 0.0), "live sit, 1 watched answer so far: not passed yet")
p, fake, tmp = run_cue([('sit', .95)] * 6, mode='live')
v = p.live_verdict()
check(v is not None and v[0] is True and abs(v[1] - 0.95) < 0.01, "live sit, 4 watched sits at 0.95: passed with that confidence")
s = p.end_cue('success', v[1], 'sit', now=T0 + 2)
check(s['decided_by'] == 'v4' and s['model'] == 'v4' and s['mode'] == 'live', "notes say v4 decided")
p, fake, tmp = run_cue([('lie', .9)] * 6, mode='live', trick='laydown', required='lie')
check(p.live_verdict()[0] is True, "live lie down: passed on 4 lies")
p, fake, tmp = run_cue([('sit', .9)] * 6, mode='live', trick='laydown', required='lie')
check(p.live_verdict() == (False, 0.0), "live lie down while she sits: not passed")
check(pv.LIVE_THRESHOLD == 0.7, "the live pass mark is 0.7")
p, fake, tmp = run_cue([('sit', .75)] * 8, mode='live')
check(p.live_verdict()[0] is True, "live sit at 0.75: passed (pass mark 0.7)")
p, fake, tmp = run_cue([('sit', .69)] * 8, mode='live')
check(p.live_verdict() == (False, 0.0), "live sit at 0.69: not passed")
p._cue['last'] = ('sit', 0.934, __import__('time').time() - 10)
check(p.latest_text() is None, "video text: nothing when the last answer is old")
p._cue['last'] = ('sit', 0.934, __import__('time').time())
check(p.latest_text() == 'v4: sit 93%', "video text: 'v4: sit 93%' while the answer is fresh")
p, fake, tmp = run_cue([('upright', .95)] * 6, mode='live', trick='come', required='stand')
check(p.live_verdict() is None, "live, come: v2 does not decide")
p, fake, tmp = run_cue([('upright', .95)] * 6, mode='live', trick='spin', required='spin')
check(p.live_verdict() is None, "live, spin: v2 does not decide")
p = pv.PoseV2(infer_fn=Fake([('sit', .9)]), notes_dir=Path(tempfile.mkdtemp()), mode_fn=lambda: 'off', threaded=False, model_fn=lambda: MODEL)
p.begin_cue('sit', 'd', 'n', 1, 'sit', now=T0)
check(p._cue is None, "setting off: nothing runs")
check(pv.DEFAULT_MODE == 'practice', "the default setting is practice")
MODEL = 'v2'
p, fake, tmp = run_cue([('sit', .95)] * 6, mode='live')
s = p.end_cue('success', 0.9, 'sit', now=T0 + 2)
check(s['model'] == 'v2' and s['decided_by'] == 'v2', "setting pose_model = v2: the notes say v2 (going back works)")
MODEL = 'v4'
check(set(pv.MODELS) == {'v2', 'v4'} and str(pv.MODELS['v2']).endswith('pose_v2/pose_v2_h8.hef')
      and str(pv.MODELS['v4']).endswith('pose_v4/pose_v4_h8.hef'), "v2's and v4's files are separate")


print("Coach engine: the rules' result is only replaced in LIVE")
from core.behavior_interpreter import TrickCheckResult  # noqa: E402
import orchestrators.coaching_engine as ce  # noqa: E402
eng = ce.CoachingEngine.__new__(ce.CoachingEngine)
eng.current_session = SimpleNamespace(trick_requested='sit', dog_id='d', dog_name='n', attempt=1)
eng.interpreter = SimpleNamespace(get_trick_rules=lambda t: {'required_behavior': {'sit': 'sit', 'laydown': 'lie'}.get(t, t)})
for mode, answers, rules_done, want_decided, want_done in (
        ('practice', [('sit', .95)] * 6, False, False, False),
        ('practice', [('other', .95)] * 6, True, False, True),
        ('live', [('sit', .95)] * 6, False, True, True),
        ('live', [('upright', .95)] * 6, True, True, False)):
    p, fake, tmp = run_cue(answers, mode=mode)
    pv._instance = p
    r = TrickCheckResult(completed=rules_done, behavior_detected='sit' if rules_done else 'stand', confidence=0.7)
    decided = eng._pose_v2_apply(r)
    check(decided == want_decided and r.completed == want_done,
          f"{mode}: rules say {'done' if rules_done else 'not done'}, v2 sees {answers[0][0]} -> "
          f"{'v2' if want_decided else 'rules'} decide, completed = {want_done}")
# LIVE keeps what the rules said
p, fake, tmp = run_cue([('lie', .95)] * 6, mode='live', trick='laydown', required='lie')
pv._instance = p
eng.current_session.trick_requested = 'laydown'
r = TrickCheckResult(completed=False, behavior_detected='stand', confidence=0.98)
eng._pose_v2_apply(r)
s = p.end_cue('success', r.confidence, r.behavior_detected, now=T0 + 3)
check(r.completed and r.behavior_detected == 'lie' and s['decided_by'] == 'v4' and s['reported']['result'] == 'success',
      "live lie down: v2 passes it and that is what is reported")
check(s['rules_would_pass'] is False and s['rules_pose_seen'] == 'stand' and s['rules']['result'] == 'not_passed_when_v2_decided',
      "the notes still say the old rules had not passed and saw 'stand'")
p, fake, tmp = run_cue([('upright', .95)] * 6, mode='live')
pv._instance = p
eng.current_session.trick_requested = 'sit'
r = TrickCheckResult(completed=True, behavior_detected='sit', confidence=0.8)
eng._pose_v2_apply(r)
s = p.end_cue('timeout', None, None, now=T0 + 3)
check(not r.completed and s['rules_would_pass'] is True and s['rules']['result'] == 'success' and s['rules']['behavior'] == 'sit'
      and s['reported']['result'] == 'timeout', "live sit: v2 says no, the notes say the old rules would have passed it")
p, fake, tmp = run_cue([('sit', .95)] * 6, mode='practice')
pv._instance = p
r = TrickCheckResult(completed=True, behavior_detected='sit', confidence=0.8)
eng._pose_v2_apply(r)
s = p.end_cue('success', 0.8, 'sit', now=T0 + 3)
check(r.completed and s['rules_would_pass'] is True and s['rules'] == s['reported'], "practice: rules decide and are recorded as before")

p, fake, tmp = run_cue([('sit', .95)] * 6, mode='live')
pv._instance = p
r = TrickCheckResult(completed=False, blocked='two_dogs')
eng._pose_v2_apply(r)
check(r.completed is False, "live: two dogs in view still blocks a pass")
pv._instance = None

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
