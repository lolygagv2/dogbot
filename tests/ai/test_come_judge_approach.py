#!/usr/bin/env python3
"""
"come" judged by approach (services/ai/come_judge.py): grows clearly, far or
out of view to close, grows then vanishes; already close = pick another
trick; and the Coach hooks that use it.

No camera or coach loop: box sizes are made up.

    env_new/bin/python tests/ai/test_come_judge_approach.py
"""
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from services.ai import come_judge as cj  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {msg}")
    else:
        FAIL += 1
        print(f"  FAIL {msg}")


def seq(spoken, watched, step=0.2):
    """Box (h, area) or None per picture: while the cue is spoken, then while watching."""
    out, t = [], 0.0
    for v in list(spoken) + list(watched):
        out.append((t, None, None) if v is None else (t, v[0], v[1]))
        t += step
    return out, 0.0, len(spoken) * step


FAR, MID, NEAR = (0.38, 0.12), (0.55, 0.22), (0.80, 0.43)

print("the rule")
v = cj.judge(*seq([FAR] * 5, [FAR, MID, MID, NEAR]))
check(v['passed'] and v['why'] == 'grew', "far, then clearly bigger on 2 pictures: pass (grew)")
v = cj.judge(*seq([FAR] * 5, [FAR] * 40))
check(not v['passed'] and not v['already_close'], "stays far: no pass")
v = cj.judge(*seq([FAR] * 5, [FAR, MID, FAR, FAR, MID, FAR]))
check(not v['passed'], "one bigger picture at a time (a jitter) is not a pass")
v = cj.judge(*seq([FAR] * 5, [(0.40, 0.14), (0.42, 0.15), (0.41, 0.15)]))
check(not v['passed'], "a small change in size (0.12 to 0.15) is not a pass")
v = cj.judge(*seq([None] * 5, [None, None, NEAR, NEAR]))
check(v['passed'] and v['why'] == 'out_of_view_to_close', "out of view, then close on 2 pictures: pass")
v = cj.judge(*seq([None] * 5, [None, None, FAR, FAR, FAR]))
check(not v['passed'], "out of view, then seen far away: no pass yet")
v = cj.judge(*seq([FAR] * 5, [FAR, (0.5, 0.19), None, None, None, None]))
check(v['passed'] and v['why'] == 'grew_then_vanished', "bigger, then gone for 0.6 s: pass (too close to see)")
v = cj.judge(*seq([FAR] * 5, [(0.3, 0.07), (0.2, 0.03), None, None, None, None]))
check(not v['passed'], "smaller, then gone (walked away): no pass")
v = cj.judge(*seq([NEAR] * 5, [NEAR] * 20))
check(not v['passed'] and v['already_close'], "already close before the cue: cannot pass, flagged already_close")
v = cj.judge(*seq([NEAR] * 5, [(1.0, 0.9)] * 5))
check(not v['passed'], "already close and gets closer: still not counted")
s, tc, tw = seq([None] * 5, [None, NEAR, NEAR])
check(not cj.judge(s, tc, tw, recently_close=True)['passed'],
      "out of view but last seen close just before the cue: not trusted as an approach")
v = cj.judge(*seq([FAR] * 3 + [MID, NEAR], [NEAR, NEAR, NEAR]))
check(v['passed'], "starts moving while the cue is still being spoken: still a pass once watching")
v = cj.judge(*seq([FAR] * 5, [FAR, (0.95, 0.30), (0.95, 0.33)]))
check(v['passed'], "any pose counts: a tall narrow box (on hind legs) that grew passes")

print("the live tracker")
j = cj.ComeJudge()
T = 1000.0
d = lambda h, w: [SimpleNamespace(x1=100, y1=100, x2=100 + w * 640, y2=100 + h * 640, confidence=0.9)]  # noqa: E731
for i in range(20):
    j.feed(d(0.38, 0.31), (640, 640), now=T + i * 0.2)
check(not j.close_now(now=T + 4), "far dog: not close, come can be asked")
j.begin(now=T + 4)
for i in range(8):
    j.feed(d(0.38, 0.31), (640, 640), now=T + 4 + i * 0.2)
j.watching(now=T + 5.6)
check(j.verdict(now=T + 5.7)['passed'] is False, "nothing yet")
for i in range(3):
    j.feed(d(0.8, 0.55), (640, 640), now=T + 5.8 + i * 0.2)
v = j.verdict(now=T + 6.5)
check(v['passed'] and v['why'] in ('grew', 'far_to_close'), f"dog walks up: pass ({v['why']})")
check(j.close_now(now=T + 6.5), "now close: the next come would be skipped")
j.feed([], (640, 640), now=T + 7.0)
j.feed([], (640, 640), now=T + 9.0)
check(j.close_now(now=T + 9.0), "vanished while close (against the lens): still counts as close")
check(not j.close_now(now=T + 30.0), "20 s later with nothing seen: no longer assumed close")
j.feed(d(0.38, 0.31), (640, 640), now=T + 31.0)
j.feed(d(0.38, 0.31), (640, 640), now=T + 31.05)
check(len(j._hist) and j._hist[-1][0] == T + 31.0, "about 5 samples a second are kept, not every frame")
check(cj.DEFAULT_MODE == 'approach', "the default setting is approach")

print("Coach hooks")
from core.behavior_interpreter import TrickCheckResult  # noqa: E402
import orchestrators.coaching_engine as ce  # noqa: E402
cj._instance = cj.ComeJudge()
eng = ce.CoachingEngine.__new__(ce.CoachingEngine)
eng._come_by_approach = lambda: True
eng.TRICKS = ['sit', 'laydown', 'come', 'spin', 'speak']
eng._forced_trick = None
eng._get_or_create_history = lambda dog: SimpleNamespace(last_tricks=['laydown'])
import time as _t  # noqa: E402
now = _t.time()
for i in range(6):
    cj._instance.feed(d(0.8, 0.55), (640, 640), now=now - 1.0 + i * 0.19)
check(eng._select_trick('dog_0') == 'spin', "rotation reaches come while the dog is close: spin is asked instead")
cj._instance = cj.ComeJudge()
for i in range(6):
    cj._instance.feed(d(0.38, 0.31), (640, 640), now=now - 1.0 + i * 0.19)
check(eng._select_trick('dog_0') == 'come', "dog far: come is asked")
eng._forced_trick, eng._forced_dog_id, eng._forced_dog_name = 'come', None, None
cj._instance = cj.ComeJudge()
for i in range(6):
    cj._instance.feed(d(0.8, 0.55), (640, 640), now=now - 1.0 + i * 0.19)
check(eng._select_trick('dog_0') == 'come', "a trick the owner forced is not swapped")

cj._instance = j2 = cj.ComeJudge()
t0 = _t.time() - 3.0
for i in range(5):
    j2.feed(d(0.38, 0.31), (640, 640), now=t0 + i * 0.2)
j2._t_cue, j2._t_watch = t0, t0 + 1.0
eng._come_active = True
r = TrickCheckResult(completed=True, behavior_detected='sit', confidence=0.98)
eng._come_apply('come', r)
check(r.completed is False and r.behavior_detected is None, "dog sits far away: the pose no longer passes come")
for i in range(3):
    j2.feed(d(0.8, 0.55), (640, 640), now=t0 + 1.2 + i * 0.2)
r = TrickCheckResult(completed=False, behavior_detected='stand', confidence=0.5)
eng._come_apply('come', r)
check(r.completed is True and r.behavior_detected == 'approach' and r.confidence >= 0.7, "dog walks up in any pose: come passes")
r = TrickCheckResult(completed=False, blocked='two_dogs')
eng._come_apply('come', r)
check(r.completed is False, "two dogs in view still blocks a pass")
r = TrickCheckResult(completed=True, behavior_detected='sit', confidence=0.9)
eng._come_apply('sit', r)
check(r.completed is True and r.behavior_detected == 'sit', "other tricks are not touched")
eng._come_active = False
r = TrickCheckResult(completed=True, behavior_detected='stand', confidence=0.9)
eng._come_apply('come', r)
check(r.completed is True, "setting 'pose': come is judged the old way")

print("retry")
def retry_engine(trick, close):
    cj._instance = cj.ComeJudge()
    t = _t.time()
    for i in range(6):
        cj._instance.feed(d(0.8, 0.55) if close else d(0.38, 0.31), (640, 640), now=t - 1.0 + i * 0.19)
    e = ce.CoachingEngine.__new__(ce.CoachingEngine)
    e._come_by_approach = lambda: True
    e.current_session = SimpleNamespace(attempt=1, trick_requested=trick, dog_name='Elsa', behavior_detected='x')
    e.calls = []
    e._emit_coach_progress = lambda payload: e.calls.append(('progress', payload['stage']))
    e._log_session = lambda success: e.calls.append(('log', success))
    e._play_audio = lambda *a, **k: e.calls.append(('audio', a[0]))
    e.fsm_state = None
    e._state_failure()
    return e
e = retry_engine('come', close=True)
check(e.fsm_state == ce.CoachState.COOLDOWN and e.current_session.attempt == 1,
      "come failed and the dog is now close: no second cue, the session ends")
check(('log', False) in e.calls and ('progress', 'retry_skipped') in e.calls, "it is logged as not passed and the app is told")
check(not any(c[0] == 'audio' for c in e.calls), "no 'no' sound for a skipped retry")
e = retry_engine('come', close=False)
check(e.fsm_state == ce.CoachState.RETRY_GREETING and e.current_session.attempt == 2, "dog still far: the retry is asked as before")
e = retry_engine('sit', close=True)
check(e.fsm_state == ce.CoachState.RETRY_GREETING, "other tricks retry as before, close or not")
e = retry_engine('come', close=True)
e._come_by_approach = lambda: False
e.fsm_state = None
e.current_session.attempt = 1
e._state_failure()
check(e.fsm_state == ce.CoachState.RETRY_GREETING, "setting 'pose': come retries as before")
cj._instance = None

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
