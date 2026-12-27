#!/usr/bin/env python3
"""
Frame Feed v1 (contract 1.0): recorder rules, upload and commands.

Runs with no camera, no relay and no robot services: frames are synthetic,
time is passed in, and everything is written under a temporary directory.

    env_new/bin/python tests/perception/test_frame_feed_recorder.py
"""
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import types
from collections import namedtuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from services.perception import frame_feed as ffm  # noqa: E402
from services.perception.frame_feed import FrameFeed  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS  {msg}")
    else:
        FAIL += 1
        print(f"FAIL  {msg}")


Det = namedtuple('Det', 'x1 y1 x2 y2 confidence')
Beh = namedtuple('Beh', 'behavior confidence dog_index')


class Settings:
    def __init__(self, value=None):
        self.d = {} if value is None else {ffm.SETTING_KEY: value}

    def get_setting(self, key, default=None):
        return self.d.get(key, default)

    def set_setting(self, key, value):
        self.d[key] = value


CTX = {'pan_deg': 12.5, 'tilt_deg': -3.0, 'ir_mode': False, 'dog_id': 'dog-1',
       'ai_size': (640, 640), 'models': ('dogpose_14', 'dogpose_14')}
SEND_CTX = {'relay_connected': True, 'live_video': False, 'stills_waiting': False}


def context(sending=False):
    return dict(SEND_CTX) if sending else dict(CTX)


T0 = 1_800_000_000.0      # wall
PREP = {'calls': [], 'refuse': None}


def prepare_tag(seconds):
    PREP['calls'].append(seconds)
    return PREP['refuse']


TMP = tempfile.mkdtemp(prefix='ff_test_')
N = [0]


def make(enabled=True, **kw):
    N[0] += 1
    root = os.path.join(TMP, f"r{N[0]}")
    os.makedirs(root)
    ff = FrameFeed(media_dir=os.path.join(root, 'media'), db_path=os.path.join(root, 'wimz.db'),
                   settings=Settings('true' if enabled else None), camera_id='imx708_wide',
                   context=context, thresholds={'sit': 0.65, 'lie': 0.70, 'stand': 0.60, 'spin': 0.70},
                   **{'wall': (lambda: T0), 'prepare_tag': prepare_tag, **kw})
    if enabled:
        ff._open_db()
        ff._load_counts()
    return ff, root


def frame(w=1280, h=720, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def dog(cx=320, cy=320, w=200, h=160, conf=0.9):
    return Det(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, conf)


T0 = 1_800_000_000.0      # wall
FR = frame()


def push(ff, t, dogs, behs=(), mode='coach', fr=None, inf=None):
    ff._process((FR if fr is None else fr, t, T0 + t, list(dogs), list(behs), mode, inf))


def rows(ff, where='1=1'):
    cols = list(ffm._COLUMNS)
    return [dict(zip(cols, r)) for r in
            ff._sql(f"SELECT {','.join(cols)} FROM {ffm.TABLE} WHERE {where} ORDER BY captured_ts, burst_seq",
                    fetch=True)]


def files(root):
    d = os.path.join(root, 'media', 'frame_feed')
    return sorted(f for f in os.listdir(d) if f.endswith('.jpg')) if os.path.isdir(d) else []


# ---------------------------------------------------------------- constants (F10)
print("== F10 constants")
EXPECT = dict(FF_MIN_DET_CONF=0.40, FF_MAX_BOXES_PER_FRAME=2, FF_CROP_PAD_FRAC=0.15, FF_CROP_LONG_EDGE_PX=512,
              FF_JPEG_QUALITY=85, FF_PERIOD_S=2.0, FF_STILL_PERIOD_S=300, FF_STILL_CENTER_FRAC=0.03,
              FF_STILL_SIZE_FRAC=0.10, FF_CLOSE_CALL_MIN_CONF=0.40, FF_CLOSE_CALL_MIN_INTERVAL_S=5,
              FF_RANDOM_PERIOD_S=600, FF_RANDOM_WAIT_S=60, FF_BURST_FPS=5, FF_BURST_PRE_S=1.0,
              FF_BURST_POST_S=2.0, FF_BARK_BURST_MIN_INTERVAL_S=30, FF_TAG_BURST_S=6.0,
              FF_TAG_MIN_INTERVAL_S=8, FF_TAG_TEXT_MAX_CHARS=40, FF_TAG_REPLY_TIMEOUT_S=10,
              FF_MAX_SAMPLES_PER_DAY=2000, FF_MAX_PERIODIC_PER_DAY=800, FF_MAX_PERIODIC_PER_HOUR=60,
              FF_MAX_BURSTS_PER_DAY=60, FF_MAX_TAG_BURSTS_PER_DAY=100, FF_QUEUE_SIZE=64,
              FF_ROBOT_DISK_MAX_MB=1500, FF_ROBOT_DISK_DAYS=7, FF_UPLOAD_MAX_PER_S=2)
check(all(getattr(ffm, k, None) == v for k, v in EXPECT.items()), "all 30 F10 constants have the contract values")

# ---------------------------------------------------------------- flag off
print("== flag off")
ff, root = make(enabled=False)
check(ff.enabled() is False, "default is off")
check(ff.start() is False and ff._worker is None, "start() starts no thread while off")
ff.feed(FR, 0.0, T0, [dog()], [], 'coach')
check(ff._q.qsize() == 0 and ff.request_burst('cue', cue='sit') is None, "feed and request_burst do nothing while off")
check(not os.path.exists(os.path.join(root, 'media')) and not os.path.exists(os.path.join(root, 'wimz.db')),
      "nothing created on disk while off")
check(ff.status_fields() == {'frame_feed_enabled': False, 'frame_feed_saved_today': 0,
                             'frame_feed_sent_today': 0, 'frame_feed_unsent': 0},
      "status has the 4 fields while off")
check(not os.path.exists(os.path.join(root, 'wimz.db')), "status read creates no database while off")
check(ff.tag_burst('sit pretty') == {'refused': 'feature_disabled'}, "tag_burst refused feature_disabled while off")
check(ff.tag_burst('') == {'refused': 'feature_disabled'}, "feature_disabled is checked before invalid_tag_text")
ffm._instance = None
ffm.feed_frame(FR, 0.0, T0, [dog()], [], 'coach')
ffm.request_burst('bark')
check(True, "module hooks are no-ops with no service")

# ---------------------------------------------------------------- crop
print("== crop")
big = frame(1280, 720, 3)
box = {'x': 0.25, 'y': 0.25, 'w': 0.5, 'h': 0.5}
img = cv2.imdecode(np.frombuffer(ffm.crop_jpeg(big, box), np.uint8), cv2.IMREAD_COLOR)
check(max(img.shape[:2]) == 512, f"long edge downscaled to 512 (got {img.shape[1]}x{img.shape[0]})")
check(abs(img.shape[1] / img.shape[0] - (0.65 * 1280) / (0.65 * 720)) < 0.02, "crop is the box padded 15 % each side")
small = cv2.imdecode(np.frombuffer(ffm.crop_jpeg(big, {'x': 0.5, 'y': 0.5, 'w': 0.1, 'h': 0.1}), np.uint8), 1)
check(small.shape[1] == round(0.13 * 1280) and small.shape[0] == round(0.13 * 720), "small crop is not upscaled")
edge = cv2.imdecode(np.frombuffer(ffm.crop_jpeg(big, {'x': 0.0, 'y': 0.0, 'w': 0.2, 'h': 0.2}), np.uint8), 1)
check(edge.shape[1] == round(0.23 * 1280), "padding is clamped at the frame edge")

# ---------------------------------------------------------------- periodic
print("== periodic")
ff, root = make()
t = 0.0
for i in range(100):                       # 10 s at 10 fps, dog walking
    push(ff, i * 0.1, [dog(cx=100 + i * 4)], [Beh('stand', 0.9, 0)])
r = rows(ff)
check(len(r) == 5 and all(x['reason'] == 'periodic' for x in r), f"moving dog: one periodic per 2.0 s (got {len(r)} in 10 s)")
check(len(files(root)) == len(r) and all(os.path.isfile(x['file_path']) for x in r), "one JPEG per row, in media/frame_feed")
check(all(os.path.basename(x['file_path']) == x['sample_id'] + '.jpg' for x in r), "file name is {sample_id}.jpg")
x = r[0]
check(x['captured_at'].endswith('Z') and len(x['captured_at']) == 24, f"captured_at ISO ms Z ({x['captured_at']})")
check((x['mode'], x['camera_id'], x['dog_id'], x['local_label'], x['local_conf']) ==
      ('coach', 'imx708_wide', 'dog-1', 'stand', 0.9), "mode, camera_id, dog_id, local_label, local_conf stored")
check((x['frame_w'], x['frame_h']) == (1280, 720), "frame_w / frame_h are the frame the crop was cut from")
check(abs(x['box_w'] - 200 / 640) < 1e-3 and abs(x['box_h'] - 160 / 640) < 1e-3 and x['box_conf'] == 0.9,
      "box is normalised from the 640x640 AI frame, before padding")
check(0 <= x['light_level'] <= 100 and x['ir_mode'] == 0 and (x['pan_deg'], x['tilt_deg']) == (12.5, -3.0),
      "light_level 0-100, ir_mode, pan_deg, tilt_deg stored")
check(x['burst_id'] is None and x['burst_seq'] is None and x['tag_text'] is None and x['cue'] is None,
      "single sample: burst_id, burst_seq, tag_text, cue are null")
check((x['detector_model'], x['pose_model']) == ('dogpose_14', 'dogpose_14'), "model names stored")

ff, root = make()
for i in range(3200):                      # 320 s, dog lying still
    push(ff, i * 0.1, [dog()], [Beh('lie', 0.9, 0)])
r = rows(ff)
check(len(r) == 2, f"still dog: 1 sample, then 1 after 300 s (got {len(r)} in 320 s)")

ff, root = make()
for i in range(100):
    push(ff, i * 0.1, [dog(conf=0.39)])
check(len(rows(ff)) == 0, "box below conf 0.40 is not a dog box")
ff, root = make()
push(ff, 0.0, [dog(100, 100, conf=0.5), dog(300, 300, conf=0.9), dog(500, 500, conf=0.7)])
r = rows(ff)
check(len(r) == 2 and sorted(x['box_conf'] for x in r) == [0.7, 0.9], "at most 2 boxes per frame, highest conf first")
ff, root = make()
push(ff, 0.0, [dog()], inf=5.0)
push(ff, 2.5, [dog(cx=400)], inf=5.0)
check(len(rows(ff)) == 1, "a frame that repeats cached detections is not a processed frame")
ff, root = make()
push(ff, 0.0, [dog()], mode='silent_guardian')
x = rows(ff)[0]
check(x['mode'] == 'silent_guardian' and x['local_label'] is None and x['local_conf'] is None,
      "no behavior label -> local_label / local_conf null")

# per-frame guess when the pipeline gave no label
Pose = namedtuple('Pose', 'keypoints detection')


def pose_for(d, conf=0.1, rear=True):
    k = np.zeros((24, 3), dtype=float)
    k[:, 0], k[:, 1], k[:, 2] = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2, conf
    if rear:                                   # four paws on the floor: the rear of the dog is in view
        for i in (0, 3, 6, 9):
            k[i] = ((d.x1 + d.x2) / 2, d.y2 - 2, 0.9)
    return Pose(k, d)


ff, root = make()
tall, flat = dog(cx=200, w=100, h=400), dog(cx=450, w=260, h=150, conf=0.8)   # FR is 16:9: AI boxes are squeezed 1.78x tall
ff._process((FR, 0.0, T0, [tall, flat], [], 'silent_guardian', None, [pose_for(tall), pose_for(flat)]))
r = {round(x['box_conf'], 1): x for x in rows(ff)}
check(r[0.9]['local_label'] == 'sit' and r[0.8]['local_label'] == 'lie' and r[0.9]['local_conf'] is not None,
      "no pipeline label (Silent Guardian): each saved box gets this frame's pose guess")
src_ = dict(ff._sql(f"SELECT local_label, label_source FROM {ffm.TABLE}", fetch=True))
check(set(src_.values()) == {'frame_guess'}, "a guessed label is marked frame_guess in the local table")
check(ffm.FrameFeed.meta_for(ff.next_unsent())['label_source'] == 'frame_guess', "label_source frame_guess is sent with the upload")
ff, root = make()
d0 = dog(w=150, h=260)
ff._process((FR, 0.0, T0, [d0], [], 'silent_guardian', None, [pose_for(d0, rear=False)]))
check(rows(ff)[0]['local_label'] is None and rows(ff)[0]['local_conf'] is None,
      "unclear view (no rear points): the frame is saved with no guess")
ff, root = make()
d1 = dog(w=150, h=260)
ff._process((FR, 0.0, T0, [d1], [Beh('stand', 0.9, 0)], 'coach', None, [pose_for(d1)]))
x = rows(ff)[0]
check((x['local_label'], x['local_conf']) == ('stand', 0.9)
      and ffm.FrameFeed.meta_for(ff.next_unsent())['label_source'] == 'pipeline',
      "a pipeline label is never replaced by the guess")
ff, root = make()
for i in range(100):
    dd = dog(cx=100 + i * 4, w=150, h=180)          # aspect 1.2 -> guess sit 0.70 (>= 0.65)
    ff._process((FR, i * 0.1, T0 + i * 0.1, [dd], [], 'coach', None, [pose_for(dd)]))
check(len(rows(ff, "reason='close_call'")) == 0 and len(rows(ff, "reason='periodic'")) == 5,
      "guessed labels do not change the sampling rules (no extra close calls)")
ff, root = make()
push(ff, 0.0, [dog()])
check(rows(ff)[0]['local_label'] is None, "no keypoints handed over: label stays null")

# ---------------------------------------------------------------- close_call
print("== close_call")
ff, root = make()
for i in range(100):                       # sit at 0.55: >= 0.40 and below sit's 0.65
    push(ff, i * 0.1, [dog(cx=100 + i * 4)], [Beh('sit', 0.55, 0)])
cc = rows(ff, "reason='close_call'")
check(len(cc) == 2, f"near-threshold label: one close_call per 5 s (got {len(cc)} in 10 s)")
ff, root = make()
for i in range(50):
    push(ff, i * 0.1, [dog(cx=100 + i * 4)], [Beh('sit', 0.66, 0)])
check(len(rows(ff, "reason='close_call'")) == 0, "label at or above its threshold is not a close call")
ff, root = make()
for i in range(50):
    push(ff, i * 0.1, [dog(cx=100 + i * 4)], [Beh('sit', 0.39, 0)])
check(len(rows(ff, "reason='close_call'")) == 0, "label below 0.40 is not a close call")
ff, root = make()
for i, lab in enumerate(['sit', 'stand', 'sit', 'sit']):
    push(ff, i * 0.2, [dog()], [Beh(lab, 0.95, 0)])
check(len(rows(ff, "reason='close_call'")) == 1, "label changed 2 times within 1.0 s -> close_call")
ff, root = make()
for i, lab in enumerate(['sit', 'stand', 'sit']):
    push(ff, i * 1.2, [dog()], [Beh(lab, 0.95, 0)])
check(len(rows(ff, "reason='close_call'")) == 0, "2 changes 1.2 s apart -> no close_call")

# ---------------------------------------------------------------- random
print("== random")
ff, root = make()
push(ff, 0.0, [dog()])
push(ff, 599.0, [dog()])
check(len(rows(ff, "reason='random'")) == 0, "no random sample before 600 s")
push(ff, 601.0, [dog()])
push(ff, 602.0, [dog()])
check(len(rows(ff, "reason='random'")) == 1, "random: first dog frame after the 600 s timer, only one")
push(ff, 1200.5, [])
push(ff, 1262.0, [dog()])
check(len(rows(ff, "reason='random'")) == 1, "random: no dog within 60 s -> that turn is skipped")
push(ff, 1801.0, [dog()])
check(len(rows(ff, "reason='random'")) == 2, "random: next turn fires again")

# ---------------------------------------------------------------- bursts
print("== bursts")


def burst_run(reason, fps=10.0, cue=None, mode='coach', trigger=3.0, total=7.0):
    ff, root = make()
    ff._enabled, ff._running = True, True
    real = time.monotonic
    step = 1.0 / fps
    n, fired = int(total * fps), None
    try:
        for i in range(n):
            t = i * step
            if fired is None and t >= trigger:
                ffm.time.monotonic = lambda: trigger
                fired = ff.request_burst(reason, cue=cue)
                ffm.time.monotonic = real
            push(ff, t, [dog(cx=100 + i)], [Beh('stand', 0.9, 0)], mode=mode)
    finally:
        ffm.time.monotonic = real
    return ff, fired


ff, b = burst_run('cue', cue='sit')
r = rows(ff, "reason='cue'")
check(len(r) == 15 and [x['burst_seq'] for x in r] == list(range(15)), f"cue burst: 15 frames, burst_seq 0-14 (got {len(r)})")
check(len({x['burst_id'] for x in r}) == 1 and all(x['cue'] == 'sit' for x in r), "one burst_id, cue name on every frame")
ts = [x['captured_at'] for x in r]
t_trig = ffm.iso_z(T0 + 3.0)
check(ts[0] == ffm.iso_z(T0 + 2.0) and ts[5] == t_trig and ts[14] == ffm.iso_z(T0 + 4.8),
      "burst runs from -1.0 s to +2.0 s; burst_seq 5 is the trigger frame")
ff, b = burst_run('treat')
r = rows(ff, "reason='treat'")
check(len(r) == 15 and all(x['cue'] is None for x in r), "treat burst: 15 frames, cue null")
ff, b = burst_run('bark', fps=2.8, mode='silent_guardian')
r = rows(ff, "reason='bark'")
check(5 <= len(r) <= 9 and len({x['burst_seq'] for x in r}) == len(r),
      f"bark burst at 2.8 fps: only the frames that exist are saved ({len(r)} of 15), no repeats")

ff, root = make()
ff._enabled, ff._running = True, True
real = time.monotonic
try:
    ffm.time.monotonic = lambda: 10.0
    ff.request_burst('bark')
    ffm.time.monotonic = lambda: 30.0
    ff.request_burst('bark')
    ffm.time.monotonic = lambda: 41.0
    ff.request_burst('bark')
finally:
    ffm.time.monotonic = real
ff._take_requests()
check(len(ff._bursts) == 2, "bark burst: at most one per 30 s")
ff._bursts.clear()
ff._n_bursts_day = ffm.FF_MAX_BURSTS_PER_DAY
ff.request_burst('cue', cue='sit')
ff._take_requests()
check(len(ff._bursts) == 0, "60 cue+treat+bark bursts a day: the 61st is not recorded")
tagb = ff.request_burst('tag', tag_text='x')
ff._take_requests()
check(len(ff._bursts) == 1 and tagb.slots == 30, "tag burst (30 frames) is not blocked by the burst cap")

# tag burst through the real threads
ff, root = make(wall=time.time)
ff.start()
import threading  # noqa: E402

stop = threading.Event()


def pump():
    i = 0
    while not stop.is_set():
        ff.feed(FR, time.monotonic(), time.time(), [dog(cx=100 + i)], [Beh('stand', 0.9, 0)], 'coach')
        i += 1
        time.sleep(0.05)


th = threading.Thread(target=pump, daemon=True)
th.start()
time.sleep(0.3)
t0 = time.monotonic()
out = ff.tag_burst('ear scratch')
dt = time.monotonic() - t0
check(set(out) == {'burst_id', 'frames_saved'} and 28 <= out['frames_saved'] <= 30,
      f"tag_burst -> burst_id + frames_saved ({out.get('frames_saved')} of 30)")
check(dt <= 7.5, f"tag_burst answers within 7.5 s ({dt:.2f} s)")
r = rows(ff, "reason='tag'")
check(len(r) == out['frames_saved'] and all(x['tag_text'] == 'ear scratch' and x['burst_id'] == out['burst_id'] for x in r),
      "tag frames carry tag_text and the burst_id that was returned")
check(ff.tag_burst('again') == {'refused': 'rate_limited'}, "second tag burst inside 8 s -> rate_limited")
check(ff.tag_burst('') == {'refused': 'invalid_tag_text'} and ff.tag_burst('   ') == {'refused': 'invalid_tag_text'}
      and ff.tag_burst('x' * 41) == {'refused': 'invalid_tag_text'} and ff.tag_burst(None) == {'refused': 'invalid_tag_text'},
      "empty / blank / 41 chars / missing -> invalid_tag_text (checked before rate_limited)")
check(PREP['calls'] == [6.5], "tag burst asks the detection loop for a 6.5 s detection window (idle / manual)")
ff._last_tag_burst = -1e9
PREP['refuse'] = 'robot_asleep'
n_before = ff._n_tag_bursts_day
check(ff.tag_burst('nap') == {'refused': 'robot_asleep'} and ff._n_tag_bursts_day == n_before
      and ff._last_tag_burst == -1e9, "asleep: refused with robot_asleep, no burst counted")
PREP['refuse'] = None
ff._n_tag_bursts_day = ffm.FF_MAX_TAG_BURSTS_PER_DAY
check(ff.tag_burst('x' * 40) == {'refused': 'rate_limited'}, "100 tag bursts a day -> rate_limited")
stop.set()
th.join()

# queue full -> drop and count, never block
for _ in range(500):
    ff._q.put_nowait(None) if not ff._q.full() else None
ff._running = False
time.sleep(0.3)
ff._running = True          # no worker now: the queue stays full
while not ff._q.full():
    ff._q.put_nowait((None, 0, 0, [], [], 'coach', None))
t0 = time.perf_counter()
for _ in range(1000):
    ff.feed(FR, 0.0, T0, [dog()], [], 'coach')
per_call_ms = (time.perf_counter() - t0)
check(ff.dropped == 1000 and ff._q.qsize() == ffm.FF_QUEUE_SIZE, "full queue (64): items are dropped and counted")
check(per_call_ms < 1.0, f"hand-off with a full queue: {per_call_ms * 1000:.1f} us per call (< 1 ms)")
ff._running = False

# ---------------------------------------------------------------- caps
print("== caps")
ff, root = make()
ff._n_periodic_hour = ffm.FF_MAX_PERIODIC_PER_HOUR
push(ff, 0.0, [dog()])
check(len(rows(ff)) == 0, "60 periodic an hour: the 61st is skipped")
ff._n_periodic_hour = 0
ff._n_periodic_day = ffm.FF_MAX_PERIODIC_PER_DAY
push(ff, 3.0, [dog(cx=400)])
check(len(rows(ff)) == 0, "800 periodic a day: no more periodic")
ff._n_periodic_day = 0
ff._n_day = ffm.FF_MAX_SAMPLES_PER_DAY
check(not ff._cap_ok('cue') and not ff._cap_ok('periodic') and ff._cap_ok('tag'),
      "2000 a day stops every reason except tag")
ff._roll_clock(T0 + 86400 * 2)
check(ff._n_day == 0 and ff._saved_today == 0, "counters reset on a new local day")

# counters survive a restart
ff, root = make()
for i in range(100):
    push(ff, i * 0.1, [dog(cx=100 + i * 4)])
ff2 = FrameFeed(media_dir=os.path.join(root, 'media'), db_path=os.path.join(root, 'wimz.db'),
                settings=Settings('true'), camera_id='imx708_wide', context=context, wall=lambda: T0 + 20)
ff2._open_db()
ff2._load_counts()
check(ff2._n_periodic_day == 5 and ff2._unsent == 5 and ff2._saved_today == 5,
      "day counters and the unsent count are rebuilt from the table after a restart")

# ---------------------------------------------------------------- upload
print("== upload")
sent = []


def fake_send(meta, filepath=None, filename=None, **kw):
    sent.append((meta, filepath, filename))
    return True


order = [x['sample_id'] for x in rows(ff2)]
check(ff2.send_next(send=fake_send) is True and sent[0][0]['sample_id'] == order[0], "oldest unsent goes first")
m = sent[0][0]
F3 = {'kind', 'sample_id', 'captured_at', 'reason', 'burst_id', 'burst_seq', 'tag_text', 'mode', 'cue', 'box',
      'frame_w', 'frame_h', 'light_level', 'ir_mode', 'pan_deg', 'tilt_deg', 'camera_id', 'local_label',
      'local_conf', 'dog_id', 'detector_model', 'pose_model'}
check(set(m) == F3 | {'label_source'} and m['kind'] == 'frame_sample' and m['label_source'] is None,
      "photo_upload metadata has the 22 F3 fields plus label_source (null when there is no label)")
check(set(m['box']) == {'x', 'y', 'w', 'h', 'conf'} and m['ir_mode'] is False, "box {x,y,w,h,conf}; ir_mode is a bool")
check(sent[0][2] == order[0] + '.jpg' and open(sent[0][1], 'rb').read(2) == b'\xff\xd8', "the file sent is the crop JPEG")
check(ff2.status_fields()['frame_feed_unsent'] == 5, "handed to the relay but not acked: still unsent")
ff2.send_next(send=fake_send)
check(sent[1][0]['sample_id'] == order[1], "next send moves on to the next sample (first one waits for its ack)")
ff2.on_ack({'kind': 'frame_sample', 'sample_id': order[0], 'ok': True})
st = ff2.status_fields()
check(st['frame_feed_unsent'] == 4 and st['frame_feed_sent_today'] == 1, "ack marks it sent: unsent 4, sent_today 1")
ff2.on_ack({'kind': 'frame_sample', 'sample_id': order[0], 'ok': True, 'duplicate': True})
check(ff2.status_fields()['frame_feed_sent_today'] == 1, "a second ack for the same sample changes nothing")
ff2.on_ack({'kind': 'treat_evidence', 'sample_id': order[1]})
check(ff2.status_fields()['frame_feed_unsent'] == 4, "an ack of another kind is ignored")
# rejected by the relay (ok:false): never resent, not counted as unsent
ff2.on_ack({'kind': 'frame_sample', 'sample_id': order[4], 'ok': False, 'error': 'bad box'})
st = ff2.status_fields()
rej = ff2._sql(f"SELECT rejected, reject_error, sent FROM {ffm.TABLE} WHERE sample_id = ?", (order[4],), fetch=True)[0]
check(rej == (1, 'bad box', 0) and st['frame_feed_unsent'] == 3 and st['frame_feed_sent_today'] == 1,
      "ack ok:false -> rejected with the error text, left out of unsent, not counted as sent")
ff2.on_ack({'kind': 'frame_sample', 'sample_id': order[4]})
check(ff2._sql(f"SELECT sent FROM {ffm.TABLE} WHERE sample_id = ?", (order[4],), fetch=True)[0][0] == 0,
      "a rejected sample stays rejected")
FAR = T0 + 10 ** 6
seen = set()
for _ in range(10):
    r_ = ff2.next_unsent(now=FAR)
    if r_ is None or r_['sample_id'] in seen:
        break
    seen.add(r_['sample_id'])
    ff2._sql(f"UPDATE {ffm.TABLE} SET last_attempt_ts = ?, attempts = 1 WHERE sample_id = ?", (FAR, r_['sample_id']))
check(seen == {order[1], order[2], order[3]}, "a rejected sample is never offered for sending again")
ff2._sql(f"UPDATE {ffm.TABLE} SET last_attempt_ts = NULL, attempts = 0")
ff2.on_ack({'kind': 'frame_sample', 'sample_id': order[2]})
check(ff2.status_fields()['frame_feed_sent_today'] == 2, "ack with no ok field marks the sample sent")
# a table made before the reject columns existed is upgraded
_old = os.path.join(TMP, 'old.db')
_c = sqlite3.connect(_old)
_c.executescript(ffm._SCHEMA.replace(",\n    rejected INTEGER NOT NULL DEFAULT 0,\n    reject_error TEXT", ""))
_had = {r[1] for r in _c.execute(f"PRAGMA table_info({ffm.TABLE})")}
_c.close()
_ffo = FrameFeed(media_dir=os.path.join(TMP, 'oldm'), db_path=_old, settings=Settings('true'),
                 camera_id='imx708_wide', context=context, wall=lambda: T0)
_ffo._open_db()
_ffo._load_counts()
check('rejected' not in _had
      and {'rejected', 'reject_error'} <= {r[1] for r in _ffo._db.execute(f"PRAGMA table_info({ffm.TABLE})")},
      "an older frame_sample_local table gains the reject columns")
ff2._sql(f"UPDATE {ffm.TABLE} SET reason = 'tag' WHERE sample_id = ?", (order[3],))
check(ff2.next_unsent()['sample_id'] == order[3], "tag frames are sent before older frames of other reasons")
ff2._sql(f"UPDATE {ffm.TABLE} SET reason = 'periodic' WHERE sample_id = ?", (order[3],))
ff3 = FrameFeed(media_dir=os.path.join(root, 'media'), db_path=os.path.join(root, 'wimz.db'),
                settings=Settings('true'), camera_id='imx708_wide', context=context, wall=lambda: T0 + 4000)
ff3._open_db()
ff3._load_counts()
check(ff3.next_unsent()['sample_id'] == order[1], "after a restart the unsent list is intact, oldest first")
for key in ('live_video', 'stills_waiting'):
    SEND_CTX[key] = True
    check(ff3._may_send() is False, f"no sending while {key}")
    SEND_CTX[key] = False
SEND_CTX['relay_connected'] = False
check(ff3._may_send() is False, "no sending while the relay is down")
SEND_CTX['relay_connected'] = True
check(ff3._may_send() is True, "sending allowed: relay up, no live video, no stills waiting")

# sender loop pace
ff, root = make()
for i in range(100):
    push(ff, i * 0.1, [dog(cx=100 + i * 4)])
stamps = []
real_send_next = ff.send_next


def timed_send():
    res = real_send_next(send=lambda meta, **kw: (stamps.append(time.monotonic()),
                                                  ff.on_ack({'kind': 'frame_sample', 'sample_id': meta['sample_id']}))
                         and True)
    return res


ff.send_next = timed_send
ff._enabled, ff._running = True, True
th = threading.Thread(target=ff._sender_loop, daemon=True)
th.start()
time.sleep(1.7)
SEND_CTX['live_video'] = True
n_at_live = len(stamps)
time.sleep(1.2)
ff._running = False
SEND_CTX['live_video'] = False
ff._wake_sender.set()
th.join(2)
gaps = [b - a for a, b in zip(stamps, stamps[1:])]
check(len(stamps) >= 3 and min(gaps) >= 0.49, f"sender: at most 2 per second (min gap {min(gaps):.2f} s)")
check(len(stamps) - n_at_live <= 1, "sender stops within 1 s when a live video session starts")

# ---------------------------------------------------------------- disk rules
print("== disk")
ff, root = make()
push(ff, 0.0, [dog()])
push(ff, 3.0, [dog(cx=400)])
old, new = rows(ff)
check(ff.prune(now=T0 + 6 * 86400) == 0, "nothing deleted before 7 days")
check(ff.prune(now=T0 + 7 * 86400 + 2) == 1 and not os.path.exists(old['file_path'])
      and os.path.exists(new['file_path']), "7 days after capture the file and row are deleted, sent or not")
ff, root = make()
push(ff, 0.0, [dog()])
push(ff, 3.0, [dog(cx=400)])
kept, gone = rows(ff)
(ff._dir() / ffm.FF_PROTECTED_FILE).write_text(f"# exam set\n{kept['sample_id']}\n")
ff.prune(now=T0 + 30 * 86400)
check(os.path.exists(kept['file_path']) and [x['sample_id'] for x in rows(ff)] == [kept['sample_id']]
      and not os.path.exists(gone['file_path']),
      "a sample listed in protected_ids.txt survives the 7-day rule; the other one is deleted")
ffm.FF_ROBOT_DISK_MAX_MB = 0.000001
ff.prune(now=T0 + 20)
check(os.path.exists(kept['file_path']), "a protected sample also survives the size limit")
ffm.FF_ROBOT_DISK_MAX_MB = 1500
ff, root = make()
for i in range(4):
    push(ff, i * 3.0, [dog(cx=100 + i * 100)])
a, b, c, d = rows(ff)
ff.on_ack({'kind': 'frame_sample', 'sample_id': c['sample_id']})
size = os.path.getsize(a['file_path'])
ffm.FF_ROBOT_DISK_MAX_MB = (size * 2.5) / (1024 * 1024)
ff.prune(now=T0 + 20)
left = {x['sample_id'] for x in rows(ff)}
check(c['sample_id'] not in left and a['sample_id'] not in left and {b['sample_id'], d['sample_id']} == left,
      "over the size limit: oldest sent goes first, then oldest unsent")
ffm.FF_ROBOT_DISK_MAX_MB = 1500

# ---------------------------------------------------------------- set_enabled
print("== set_frame_feed")
ff, root = make(enabled=False, wall=time.time)
ff._settings = Settings()
check(ff.set_enabled(True) is True and ff._settings.d[ffm.SETTING_KEY] == 'true' and ff._running,
      "enable: written to settings and running at once")
check(ff.status_fields()['frame_feed_enabled'] is True, "status shows frame_feed_enabled true")
ff.feed(FR, time.monotonic(), time.time(), [dog()], [], 'coach')
time.sleep(0.4)
n_on = len(files(root))
check(n_on == 1, "enabled: a fed frame is saved by the worker")
check(ff.set_enabled(False) is False and ff._settings.d[ffm.SETTING_KEY] == 'false', "disable: written to settings")
ff.feed(FR, time.monotonic(), time.time(), [dog(cx=500)], [], 'coach')
time.sleep(0.4)
check(len(files(root)) == n_on and ff._q.qsize() == 0, "disabled: nothing more is saved")
ff2 = FrameFeed(settings=ff._settings, camera_id='imx708_wide')
check(ff2.enabled() is False, "the stored value is what a restart reads")
ff.stop()

# ---------------------------------------------------------------- commands (F4)
print("== commands")
pushed = []
fake_be = types.ModuleType('services.cloud.behavior_events')
fake_be.get_behavior_event_service = lambda: types.SimpleNamespace(emit_status_now=lambda: pushed.append(1))
sys.modules['services.cloud.behavior_events'] = fake_be
from services.cloud import tool_dispatcher as td  # noqa: E402

ff, root = make(enabled=False, wall=time.time)
ff._settings = Settings()
ffm._instance = ff
me = types.SimpleNamespace()
ev = threading.Event()
out = td.ToolDispatcher._tool_tag_burst(me, {'tag_text': 'paw'}, ev)
check(out == td._err('feature_disabled', out['error']['message']), "tag_burst command while off -> feature_disabled")
out = td.ToolDispatcher._tool_set_frame_feed(me, {'enabled': True}, ev)
check(out == {'ok': True, 'frame_feed_enabled': True} and len(pushed) == 1,
      "set_frame_feed true -> {frame_feed_enabled: true} and status sent at once")
out = td.ToolDispatcher._tool_set_frame_feed(me, {'enabled': True}, ev)
check(out['frame_feed_enabled'] is True and len(pushed) == 1, "same value again: no extra status")
check(td.ToolDispatcher._tool_set_frame_feed(me, {'enabled': 'yes'}, ev)['ok'] is False
      and ff.enabled() is True, "enabled that is not a bool is refused and changes nothing")
check(td.ToolDispatcher._tool_tag_burst(me, {'tag_text': ''}, ev)['error']['code'] == 'invalid_tag_text',
      "tag_burst command with empty text -> invalid_tag_text")
out = td.ToolDispatcher._tool_set_frame_feed(me, {'enabled': False}, ev)
check(out == {'ok': True, 'frame_feed_enabled': False} and len(pushed) == 2,
      "set_frame_feed false -> {frame_feed_enabled: false} and status sent at once")
ff.stop()
ffm._instance = None
from services.power.sleep_manager import is_action_command  # noqa: E402
check(not is_action_command('set_frame_feed') and not is_action_command('tag_burst'),
      "neither command wakes a sleeping robot")

# ---------------------------------------------------------------- privacy
print("== privacy")
src = open(ffm.__file__).read()
check('imwrite' not in src and 'arecord' not in src and 'parec' not in src and 'wave' not in src,
      "module never writes a full frame and never touches audio")
check('process_frame' not in src and 'request_detection' not in src and '.infer' not in src,
      "module never starts an inference")
db = sqlite3.connect(os.path.join(root, 'wimz.db'))
cols = {r[1] for r in db.execute(f"pragma table_info({ffm.TABLE})")}
check(set(ffm._COLUMNS) <= cols, "frame_sample_local has every F3 field plus file_path, sent, sent_at")
db.close()

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{PASS} passed, {FAIL} failed")
sys.stdout.flush()
os._exit(1 if FAIL else 0)
