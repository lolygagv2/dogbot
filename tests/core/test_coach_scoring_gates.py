#!/usr/bin/env python3
"""
Coach scoring fixes from the 2026-12-27 session: cut / too-large box, two
dogs, several-frame hold, spin as one full turn, speak on a real bark score,
one treat event per treat.

No camera, microphone, relay or motor: events and audio are synthetic.

    env_new/bin/python tests/core/test_coach_scoring_gates.py
"""
import os
import sys
import tempfile
import threading
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS  {msg}")
    else:
        FAIL += 1
        print(f"FAIL  {msg}")


# ---------------------------------------------------------------- interpreter
print("== interpreter gates")
from core import behavior_interpreter as bi  # noqa: E402

W = H = 640
GOOD = [200, 150, 440, 500]            # inside the frame, 22 % of it
CUT_BOTTOM = [200, 250, 440, 640]
CUT_LEFT = [0, 150, 240, 500]
HUGE = [40, 40, 600, 600]              # 77 % of the frame, not touching an edge

check(bi.framing_problem(GOOD, W, H) is None, "box inside the frame: can be judged")
check(bi.framing_problem(CUT_BOTTOM, W, H) == 'cut' and bi.framing_problem(CUT_LEFT, W, H) == 'cut',
      "box at the bottom or side edge: cut")
check(bi.framing_problem(HUGE, W, H) == 'too_large', "box over 60 % of the frame: too large")
check(bi.framing_problem(None, W, H) is None and bi.framing_problem(GOOD, None, None) is None,
      "no box information: not blocked (older events still work)")


def interp():
    it = bi.BehaviorInterpreter()
    it.reset_tracking()
    return it


def ev(it, behavior, conf=0.9, bbox=GOOD, dogs=1, name=None, method=None):
    it._update_detection(behavior, conf, time.time(), dog_name=name, bbox=bbox,
                         frame_size=(W, H), dogs_in_frame=dogs, method=method)


def hold(it, seconds):
    it._behavior_start_time -= seconds        # as if the pose began earlier


it = interp()
for _ in range(2):
    ev(it, 'sit')
hold(it, 1.5)
r = it.check_trick('sit')
check(not r.completed and r.reason.startswith('Frames'), "2 sit frames held 1.5 s: not yet a success (needs 3 frames)")
ev(it, 'sit')
check(it.check_trick('sit').completed, "3 sit frames held 1.5 s: success")

it = interp()
for _ in range(6):
    ev(it, 'sit', conf=0.92, bbox=CUT_BOTTOM)
hold(it, 2.0)
r = it.check_trick('sit')
check(not r.completed and r.blocked == 'cut' and it.blocked_reason() == 'cut',
      "sit at 0.92 on a box cut by the frame edge is never scored (02:21:26 case)")
it = interp()
it.check_trick('come')                              # the coach is watching a "come"
for _ in range(4):
    ev(it, 'stand', conf=0.82, bbox=CUT_BOTTOM)
hold(it, 2.0)
r = it.check_trick('come')
check(r.completed and r.blocked is None and it.blocked_reason() is None,
      "come: a standing dog cut by the frame edge (right at the robot) still succeeds (04:03:28 case)")
it.check_trick('sit')
ev(it, 'sit', conf=0.92, bbox=CUT_BOTTOM)
check(it.blocked_reason() == 'cut', "the cut rule is back as soon as another trick is watched")
it = interp()
for _ in range(6):
    ev(it, 'sit', conf=0.92, bbox=HUGE)
check(not it.check_trick('sit').completed and it.blocked_reason() == 'too_large',
      "dog against the lens (box too large) is never scored")

it = interp()
for _ in range(3):
    ev(it, 'sit')
hold(it, 1.5)
ev(it, 'sit', bbox=CUT_BOTTOM)
check(it.check_trick('sit').completed, "one cut frame does not drop a pose that is already held")
ev(it, 'sit', bbox=CUT_BOTTOM)
check(not it.check_trick('sit').completed, "two cut frames in a row drop the hold")
for _ in range(3):
    ev(it, 'sit')
r = it.check_trick('sit')
check(not r.completed and r.reason.startswith('Hold'), "after backing up the hold starts again from zero")

it = interp()
for _ in range(5):
    ev(it, 'lie', conf=0.95, dogs=2)
hold(it, 2.0)
check(not it.check_trick('laydown', dog_id='elsa').completed and it.blocked_reason() == 'two_dogs',
      "two dogs in view, dog not identified: lie at 0.95 is not scored (02:17:18 case)")
it = interp()
for _ in range(3):
    ev(it, 'lie', conf=0.95, dogs=2, name='elsa')
hold(it, 1.5)
check(it.check_trick('laydown', dog_id='elsa').completed, "two dogs, the pose is on the identified session dog: scored")
it = interp()
for _ in range(3):
    ev(it, 'lie', conf=0.95, dogs=2, name='bezik')
hold(it, 1.5)
check(not it.check_trick('laydown', dog_id='elsa').completed, "two dogs, the pose is on the other dog: not scored")
it = interp()
for _ in range(3):
    ev(it, 'lie', conf=0.95, dogs=1)
hold(it, 1.5)
check(it.check_trick('laydown', dog_id='elsa').completed, "one dog in view: scored as before")

# spin
it = interp()
ev(it, 'stand')
ev(it, 'spin', conf=0.8)
for _ in range(6):
    ev(it, 'spin', conf=0.98)
check(it._last_behavior == 'stand' and not it.check_trick('spin').completed,
      "the pose model's single-frame spin label never scores, however confident or repeated")
ev(it, 'spin', conf=0.8, method='turn', bbox=CUT_LEFT)
hold(it, 0.4)
check(it._last_behavior == 'spin' and it.check_trick('spin').completed,
      "a full-turn spin is accepted at once, even with the box cut on that frame")
it = interp()
ev(it, 'spin', conf=0.8, method='turn', dogs=2)
check(it._last_behavior is None, "full turn with two unidentified dogs in view: not scored")

# ---------------------------------------------------------------- turn tracker
print("== turn tracker")
from services.ai.turn_tracker import TurnTracker  # noqa: E402
from services.ai import dog_keypoints as KP  # noqa: E402

check((KP.NOSE, KP.CHIN, KP.TAIL_START, KP.WITHERS, KP.FRONT_LEFT_PAW, KP.FRONT_RIGHT_PAW) == (16, 17, 12, 22, 0, 6),
      "keypoint order is the dogpose_14 (Stanford-dogs) layout")
from services.ai.geometric_classifier import GeometricClassifier as _G  # noqa: E402
from services.ai.pose_validator import PoseValidator as _PV  # noqa: E402
check((_G.NOSE, _G.LEFT_WRIST, _G.RIGHT_WRIST, _G.LEFT_ANKLE, _G.RIGHT_ANKLE, _G.TAIL_BASE) == (16, 0, 6, 3, 9, 12)
      and _PV.KEYPOINT_NAMES[16] == 'nose' and (0, 1) in _PV.LIMB_PAIRS,
      "geometric rules and pose validator use that order")


def _standing_dog():
    """Standing dog in a 270x280 box at (100,100): head top, four paws at the bottom."""
    k = np.zeros((24, 3), dtype=float)
    put = lambda i, x, y: k.__setitem__(i, (x, y, 0.9))  # noqa: E731
    for i, x in ((KP.NOSE, 360), (KP.CHIN, 358), (KP.LEFT_EYE, 355), (KP.RIGHT_EYE, 358),
                 (KP.LEFT_EAR_BASE, 350), (KP.RIGHT_EAR_BASE, 352)):
        put(i, x, 130)
    put(KP.WITHERS, 320, 170); put(KP.THROAT, 345, 175); put(KP.TAIL_START, 130, 170); put(KP.TAIL_END, 105, 140)
    for paw, knee, elbow, x in ((0, 1, 2, 330), (6, 7, 8, 340), (3, 4, 5, 150), (9, 10, 11, 160)):
        put(paw, x, 370); put(knee, x, 310); put(elbow, x, 250)
    return k


g = _G()
bb = (100.0, 100.0, 370.0, 380.0)
lab, conf, how = g.classify_still(_standing_dog(), bb)
check(lab == 'stand' and how == 'geometric', f"a standing dog (rump high above the rear paws) reads stand ({lab} {conf:.2f})")
check(all(KP.NEVER_SEEN[i] in (20, 21, 22, 23) for i in range(4)) and not set(KP.HEAD) & set(KP.NEVER_SEEN)
      and not set(KP.FACE) & set(KP.NEVER_SEEN), "no rule group uses the four points the model never outputs")

# Real pictures: the owner's tagged frames of 2026-12-27 (keypoints from dogpose_14, stored).
import json as _json  # noqa: E402
_F = _json.load(open(os.path.join(os.path.dirname(__file__), 'data_owner_tagged_keypoints_2026_12_27.json')))
def _labels(rows):
    return [g.classify_still(np.array(r['kpts']), tuple(r['box']), box_bottom_frac=r['bottom'])[0] for r in rows]
def _agree(rows):
    return sum(l == r['tag'] for r, l in zip(rows, _labels(rows)))
_tune = [r for r in _F if r['set'] == 'tune']; _hold = [r for r in _F if r['set'] == 'holdout']
for tag, need in (('sit', 9), ('stand', 4)):
    S = [r for r in _tune if r['tag'] == tag]
    check(_agree(S) >= need, f"tagged {tag} frames: rules agree on {_agree(S)}/{len(S)} (need {need})")
_wrong = [(r['tag'], l) for r, l in zip(_F, _labels(_F)) if l not in (r['tag'], 'unclear')]
check(not _wrong, f"no tagged frame is given a WRONG pose (wrong: {_wrong})")
S = [r for r in _F if r['tag'] == 'lie']
check(set(_labels(S)) == {'unclear'}, "lie stays strict: the camera-facing lying burst is unclear, never sit or stand")
S = [r for r in _hold if r['tag'] == 'stand']
check(set(_labels(S)) == {'unclear'}, "stand burst seen from behind at the bottom edge is 'unclear', not 'sit'")
S = [r for r in _F if r['set'] == 'coach_test']
check(len(S) == 4 and _labels(S) == ['sit'] * 4,
      f"coach test 04:02:36-37: the dog sitting side-on scores sit, not 'from behind' ({_labels(S)})")

# Unclear views never give a pose
_front = _standing_dog()
for i in KP.REAR_POINTS:
    _front[i, 2] = 0.05
check(g.classify_still(_front, bb)[::2] == ('unclear', 'front_no_rear'), "dog facing the camera with no rear points -> unclear")
_behind = _standing_dog()
for i in KP.REAR_PAWS:
    _behind[i, 1] = 378.0                      # rear paws lower in the picture than the front paws
for i in KP.FRONT_PAWS:
    _behind[i, 1] = 350.0
check(g.classify_still(_behind, bb, box_bottom_frac=1.0)[::2] == ('unclear', 'from_behind'), "rear paws nearer the camera, box on the bottom edge -> unclear (from behind)")
check(g.classify_still(_behind, bb, box_bottom_frac=0.85)[0] != 'unclear', "same paws but the box clear of the bottom edge (side-on dog) -> judged")
check(g.classify(_behind, bb, 'unclear_test', box_bottom_frac=1.0)[0] == 'unclear', "the live classify() path gives unclear too")

# Squeezed AI frame (720p stream -> square AI frame): box shapes are put back in proportion
_sq = _standing_dog(); _sq[:, 1] = 100 + (_sq[:, 1] - 100) * (1280 / 720)
_bsq = (bb[0], bb[1], bb[2], 100 + (bb[3] - 100) * (1280 / 720))
g2 = _G(); g2.aspect_scale = 720 / 1280
check(g2.classify_still(_sq, _bsq)[:2] == g.classify_still(_standing_dog(), bb)[:2],
      "a box squeezed 1.78x too tall reads the same pose once aspect_scale is set")

# The LSTM never decides sit / lie / stand alone.
import types as _types  # noqa: E402
from core.ai_controller_3stage_fixed import AI3StageControllerFixed as _AI  # noqa: E402
_me = _types.SimpleNamespace(geometric_classifier=g, input_size=(640, 640))
_pose = _types.SimpleNamespace(keypoints=_standing_dog(), detection=_types.SimpleNamespace(x1=bb[0], y1=bb[1], x2=bb[2], y2=bb[3]))
b, c, m = _AI._rules_must_agree(_me, _pose, 'lie', 0.98)
check(b == 'stand' and m.startswith('geometric_overrules_lstm') and c < 0.98, f"LSTM 'lie' 0.98 on a standing dog is overruled by the rules ({b} {c:.2f} {m})")
b, c, m = _AI._rules_must_agree(_me, _pose, 'stand', 0.91)
check((b, c, m) == ('stand', 0.91, 'lstm'), "LSTM label stands when the rules give the same one")
_pose_front = _types.SimpleNamespace(keypoints=_front, detection=_pose.detection)
b, c, m = _AI._rules_must_agree(_me, _pose_front, 'sit', 0.97)
check(b == 'unclear' and c == 0.0, f"LSTM 'sit' 0.97 on an unclear view stays unclear ({b} {m})")

BOX = (100.0, 100.0, 400.0, 400.0)


def kp(dx, face=0.9, body=0.9):
    """24 keypoints; shoulders at centre + dx/2 box widths, rump at centre - dx/2."""
    k = np.zeros((24, 3), dtype=float)
    cx, w = 250.0, 300.0
    k[KP.WITHERS] = k[KP.THROAT] = (cx + dx * w / 2, 200, body)
    k[KP.TAIL_START] = (cx - dx * w / 2, 220, body)
    for i in KP.FACE:
        k[i] = (cx, 150, face)
    return k


def run(tr, seq, dt=0.2, t0=100.0, dog='dog_0'):
    hits = []
    for i, (dx, face) in enumerate(seq):
        done, conf = tr.update(dog, kp(dx, face), BOX, t0 + i * dt)
        if done:
            hits.append((round(i * dt, 1), conf))
    return hits


RIGHT, LEFT, FRONT, BACK = (0.5, 0.6), (-0.5, 0.6), (0.0, 0.9), (0.0, 0.1)
full_turn = [RIGHT, RIGHT, BACK, LEFT, LEFT, FRONT, RIGHT]
h = run(TurnTracker(), full_turn)
check(len(h) == 1 and h[0][1] == 0.9, f"side -> away -> other side -> toward -> side: one spin ({h})")
h = run(TurnTracker(), [RIGHT, RIGHT, FRONT, LEFT, LEFT, FRONT, RIGHT])
check(h == [], "turned to the other side and came back the same way: not a spin")
h = run(TurnTracker(), [RIGHT, LEFT, RIGHT])
check(len(h) == 1 and h[0][1] == 0.8, "end-on frames missed (blur): still one spin, lower confidence")
h = run(TurnTracker(), [RIGHT] * 5 + [BACK] * 5 + [LEFT] * 5 + [FRONT] * 4 + [RIGHT], dt=0.2)
check(len(h) == 1, "a slow turn with a pause half way (3.8 s) is one spin")
h = run(TurnTracker(), [RIGHT, BACK, LEFT] + [LEFT] * 22 + [FRONT, RIGHT], dt=0.2)
check(h == [], "half a turn, 4.6 s standing, then the other half: too slow to be one spin")
h = run(TurnTracker(), [RIGHT] * 30)
check(h == [], "a dog standing side-on never spins")
h = run(TurnTracker(), [(0.1, 0.9), (-0.1, 0.9)] * 15)
check(h == [], "a dog facing the camera and shifting is not a spin")
h = run(TurnTracker(), full_turn + [BACK, LEFT, FRONT, RIGHT])
check(len(h) == 2, "a second full turn right after counts again (the first one is not reused)")
tr = TurnTracker()
run(tr, [RIGHT, BACK, LEFT])
tr.reset()
h = run(tr, [FRONT, RIGHT], t0=101.0)
check(h == [], "reset at the cue: movement from before the cue does not count")
k = kp(0.5)
k[KP.TAIL_START, 2] = 0.1
tr = TurnTracker()
tr.update('d', k, BOX, 1.0)
check(tr._dogs['d']['phases'] == [], "rump not visible: frame ignored")

# ---------------------------------------------------------------- speak judge
print("== speak judge")
from services.media import speak_judge as sj  # noqa: E402


class FakeClf:
    """Scores by the loudest sample: 0.9 = bark, 0.5 = speech, 0.3 = bark under speech, else quiet."""

    def window_scores(self, x, names):
        peak = float(np.max(np.abs(x)))
        out = {n: 0.0 for n in names}
        if peak > 0.85:
            out.update({'Bark': 0.8, 'Dog': 0.8})
        elif peak > 0.45:
            out.update({'Speech': 0.9})
        elif peak > 0.25:
            out.update({'Bark': 0.35, 'Dog': 0.4, 'Speech': 0.6})
        elif peak > 0.15:
            out.update({'Bark': 0.2, 'Dog': 0.3})
        return out


def burst(amp, n=sj.HOP):
    t = np.arange(n) / sj.SAMPLE_RATE
    env = np.zeros(n)
    env[: n // 3] = 1.0                       # one short burst, not a long tone
    return (amp * env * np.sign(np.sin(2 * np.pi * 700 * t))).astype(np.float32)


def judge(busy=lambda: False):
    d = tempfile.mkdtemp(prefix='speak_')
    return sj.SpeakJudge(classifier=FakeClf(), mic=object(), speaker_busy_fn=busy, clip_dir=d), d


def feed(j, amps, t0=1000.0):
    j.started_at = t0
    j.available = True
    for i, a in enumerate(amps):
        j.feed(burst(a) if a else np.zeros(sj.HOP, dtype=np.float32), t0 + (i + 1) * 0.25)


QUIET = [0.0] * 6
j, d = judge()
feed(j, QUIET + [0.9] + QUIET)
b = j.best_bark(1000.0)
check(b is not None and abs(b['bark'] - 0.8) < 1e-6, "a bark after the cue is accepted; confidence is the bark score (0.8)")
path = j.finish('success')
check(path and os.path.getsize(path) > 16000 and '_success_0.80' in path, f"a clip is saved with the result ({os.path.basename(path or '')})")
j, d = judge()
feed(j, QUIET + [0.2, 0.2] + QUIET)
check(j.best_bark(1000.0) is None and j.summary()['max_bark'] == 0.2, "noise with a weak bark score (0.2 < 0.30) is not a bark")
path = j.finish('timeout')
check(path and '_timeout_none' in path, "a clip is saved for a failed attempt too")
j, d = judge()
feed(j, QUIET + [0.5, 0.5, 0.5] + QUIET)
check(j.best_bark(1000.0) is None, "a voice is not a bark")
j, d = judge()
feed(j, QUIET + [0.3, 0.3] + QUIET)
check(j.best_bark(1000.0) is None, "bark-like sound under louder speech (TV, people) is not accepted")
busy = {'on': False}
j, d = judge(busy=lambda: busy['on'])
j.started_at, j.available = 1000.0, True
for i, a in enumerate(QUIET + [0.9, 0.0] + QUIET):
    busy['on'] = (i == 6)
    j.feed(burst(a) if a else np.zeros(sj.HOP, dtype=np.float32), 1000.0 + (i + 1) * 0.25)
check(j.best_bark(1000.0) is None and j.summary()['own_sound_windows'] >= 4,
      "a bark-like sound while the robot's own speaker plays is ignored")
j, d = judge()
feed(j, [0.9] + QUIET + QUIET)
check(j.best_bark(1000.0 + 2.0) is None and j.best_bark(1000.0) is not None,
      "a bark from before the listening start does not count")

# coach verdict helper
import orchestrators.coaching_engine as ce  # noqa: E402

me = types.SimpleNamespace(bark_count=3, _listening_started_at=1000.0)
j, d = judge()
feed(j, QUIET + [0.2] + QUIET)
me._speak_judge = j
check(ce.CoachingEngine._speak_verdict(me, 1) == (False, 0.0),
      "3 gate events but no classifier bark: speak is not a success (02:20:43 case)")
j, d = judge()
feed(j, QUIET + [0.9] + QUIET)
me._speak_judge = j
check(ce.CoachingEngine._speak_verdict(me, 1) == (True, 0.8), "classifier bark: success with confidence 0.8, never 1.0")
me._speak_judge = None
check(ce.CoachingEngine._speak_verdict(me, 1) == (True, 0.5), "judge unavailable: gate fallback reports 0.5")

# back-up wait
print("== back up")
said, progress = [], []
blocked = {'r': None}
coach = types.SimpleNamespace(
    current_session=types.SimpleNamespace(command_time=5.0),
    interpreter=types.SimpleNamespace(blocked_reason=lambda: blocked['r']),
    _play_audio=lambda f, wait=True, timeout=5.0: said.append(f),
    _emit_coach_progress=lambda d: progress.append(d),
    BACK_UP_REPEAT_S=ce.CoachingEngine.BACK_UP_REPEAT_S, BACK_UP_MAX_EXTRA_S=ce.CoachingEngine.BACK_UP_MAX_EXTRA_S)
wait = lambda: ce.CoachingEngine._unscorable_wait(coach, 'sit', 'elsa')  # noqa: E731
check(wait() == 0.0 and said == [], "dog well framed: no prompt, no extra time")
blocked['r'] = 'too_large'
wait()
time.sleep(0.3)
extra = wait()
check(said == ['back_up.mp3'] and progress[-1]['stage'] == 'back_up', "dog too close: 'back up' is played once and the app is told")
check(0.25 <= extra <= 0.6, f"time spent too close is added to the watch window ({extra:.2f} s)")
coach._unscorable['extra'] = 9.9
time.sleep(0.3)
check(wait() == 10.0, "extra time is capped at 10 s")
blocked['r'] = 'two_dogs'
coach._unscorable['said'] = 0.0
before = coach._unscorable['extra']
wait()
check(said == ['back_up.mp3'] and progress[-1]['stage'] == 'two_dogs' and coach._unscorable['extra'] == before,
      "two dogs: the app is told, no 'back up', no extra time")
coach.current_session.command_time = 9.0
blocked['r'] = None
check(wait() == 0.0, "a new cue starts with no extra time")

# ---------------------------------------------------------------- treat events
print("== treat events")
fake_ws = types.ModuleType('api.ws')
sys.modules.setdefault('api.ws', fake_ws)
from services.cloud import behavior_events as be  # noqa: E402

sent, stills = [], []
svc = be.BehaviorEventService.__new__(be.BehaviorEventService)
svc._lock = threading.RLock()
svc._coach = {'treats': 0}
svc.config = {'treat_still_delay_s': 0}
svc._emitter = types.SimpleNamespace(emit=lambda etype, data, **kw: sent.append((etype, data)))
svc._emit_with_still = lambda etype, data, delay, **kw: stills.append((etype, data))
svc._emit_status = lambda now, force: None


def dispense(n, **extra):
    del sent[:], stills[:]
    svc._on_reward(types.SimpleNamespace(subtype='treat_dispensed', timestamp=1.0, data={
        'reason': 'coaching_reward', 'treats_dispensed': n, 'timestamp': 1798337000.0, **extra}))
    return len(sent) + len(stills)


check(dispense(1) == 1 and len(stills) == 1, "1 treat dropped: 1 treat event (with the still)")
check(dispense(2, evidence_id='ev1') == 2 and len(stills) == 1 and sent[0][1]['evidence_id'] == 'ev1',
      "2 treats dropped in one dispense: 2 treat events, one still")
check(svc._coach['treats'] == 3, "the coach session counts treats, not dispenses")
check(dispense(None) == 1, "older dispenser event without a count: 1 event")

print(f"\n{PASS} passed, {FAIL} failed")
sys.stdout.flush()
os._exit(1 if FAIL else 0)
