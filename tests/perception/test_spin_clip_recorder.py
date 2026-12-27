#!/usr/bin/env python3
"""
Spin clip recorder (services/perception/spin_clip.py): every camera frame of a
spin cue saved with its time, the detector's box next to its frame, the last
20 clips kept.

No camera: a fake one calls the hook the way Picamera2 does.

    env_new/bin/python tests/perception/test_spin_clip_recorder.py
"""
import csv
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from services.perception import spin_clip as sc  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {msg}")
    else:
        FAIL += 1
        print(f"  FAIL {msg}")


class FakeRequest:
    def __init__(self, ts_ns, value):
        self.ts, self.value = ts_ns, value

    def get_metadata(self):
        return {'SensorTimestamp': self.ts, 'ExposureTime': 32876, 'FrameDuration': 33327, 'AnalogueGain': 4.49}

    def make_array(self, name):
        a = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        a[:8, :8] = self.value
        return a


class FakeCamera:
    post_callback = None

    def capture_request(self):
        pass


tmp = Path(tempfile.mkdtemp(prefix='spinclip_'))
try:
    print("recording")
    rec = sc.SpinClip(root=tmp, keep=20)
    cam = FakeCamera()
    check(rec.hook_camera(cam) and cam.post_callback is not None, "the camera hands over every frame through its hook")
    cam.post_callback(FakeRequest(1, 0))
    check(not any(tmp.iterdir()), "no clip open: frames are ignored, nothing written")
    check(rec.begin('sit', 'd', 'Elsa', 1) is None and not rec.active, "a sit cue does not record")
    check(rec.begin('spin', 'dog_0', 'Elsa', 1) is not None and rec.active, "a spin cue starts a clip")
    base = 5_000_000_000
    t0 = time.perf_counter()
    for i in range(60):                               # 2 s of camera at 30 a second
        if i == 20:
            rec.mark_watching()
        cam.post_callback(FakeRequest(base + i * 33_327_000, i))
        if i % 4 == 0:                                # the detector sees about every 4th frame
            dogs = [] if i in (24, 28) else [SimpleNamespace(x1=64, y1=128, x2=384, y2=448, confidence=0.8)]
            rec.note_boxes(dogs, (640, 640), base + i * 33_327_000, time.time())
        time.sleep(0.0333)
    done = rec.end('timeout', None, None)
    check(not rec.active and done and Path(done['folder']).is_dir(), "the clip ends with the answer window")
    cam.post_callback(FakeRequest(base + 61 * 33_327_000, 99))
    check(rec.wait_idle(), "the writer finishes")
    d = Path(done['folder'])
    info = json.load(open(d / 'clip.json'))
    rows = list(csv.DictReader(open(d / 'frames.csv')))
    jpgs = sorted(os.listdir(d / 'frames'))
    check(info['frames_from_camera'] == 60 and info['frames_saved'] == 60 and info['frames_dropped'] == 0,
          f"all 60 frames saved, none dropped ({info['frames_saved']})")
    check(len(rows) == 60 and len(jpgs) == 60, "one picture and one table row per frame")
    check(info['source'] == 'camera_every_frame' and info['frame_size'] == [640, 640], "full frames, straight from the camera")
    check(29.5 <= info['frames_per_second'] <= 30.5, f"measured rate is the camera's: {info['frames_per_second']} a second")
    gaps = [float(b['seconds_from_cue']) - float(a['seconds_from_cue']) for a, b in zip(rows, rows[1:])]
    check(all(abs(g - 0.033327) < 0.0002 for g in gaps), "frame times follow the sensor's own clock (33.3 ms apart)")
    check(rows[0]['time_utc'].endswith('Z') and rows[0]['exposure_us'] == '32876', "each row has the UTC time and the exposure")
    check(rows[5]['phase'] == 'cue_spoken' and rows[40]['phase'] == 'watching'
          and rows[5]['seconds_from_watch_start'].startswith('-'), "rows are marked cue spoken / watching")
    with_box = [r for r in rows if r['box_w']]
    check(len(with_box) == 13 and rows[0]['box_x'] == '0.1' and rows[0]['box_h'] == '0.5',
          f"the detector's box sits on the frame it was found on ({len(with_box)} of 15 detector frames)")
    check(rows[24]['dogs_in_view'] == '0' and rows[24]['box_w'] == '', "a detector frame with no dog is marked 0 dogs, no box")
    check(rows[1]['dogs_in_view'] == '' and rows[1]['box_w'] == '', "frames the detector never saw have no box")
    check(info['detector_frames'] == 15 and info['detector_frames_with_dog'] == 13, "the clip notes how often the detector looked")
    check(info['reported']['result'] == 'timeout' and 'old' in info['judged_by'], "the old rule's result is kept with the clip")
    print(f"       ({(time.perf_counter() - t0) * 1000 / 60:.1f} ms per frame of wall time, 33.3 = real time)")

    print("pace of the writer")
    import cv2
    a = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    for i in range(30):
        cv2.imwrite(str(tmp / 'pace.jpg'), a, [cv2.IMWRITE_JPEG_QUALITY, sc.JPEG_QUALITY])
    ms = (time.perf_counter() - t0) / 30 * 1000
    os.remove(tmp / 'pace.jpg')
    check(ms < 30, f"one 640x640 JPEG takes {ms:.1f} ms even for a noise picture (33 ms available)")

    print("overflow and safety")
    rec2 = sc.SpinClip(root=tmp, keep=20)
    rec2._writer = SimpleNamespace(is_alive=lambda: True)      # writer stalled
    rec2.hook_camera(cam)
    rec2.begin('spin', 'dog_0', 'Elsa', 2)
    for i in range(sc.QUEUE_FRAMES + 7):
        cam.post_callback(FakeRequest(base + i, i))
    check(rec2._clip['dropped'] == 7, "a stalled writer drops frames and counts them; the camera is never blocked")
    rec2._clip['t_cue'] -= sc.MAX_CLIP_S + 1
    n = rec2._clip['n_seen']
    cam.post_callback(FakeRequest(base, 0))
    check(rec2._clip['n_seen'] == n, f"a cue that never ends stops recording after {sc.MAX_CLIP_S:.0f} s")
    bad = SimpleNamespace(get_metadata=lambda: 1 / 0)
    rec2._clip['t_cue'] = time.time()
    cam.post_callback(bad)
    check(rec2._clip['errors'] == 1, "an error in the hook is counted, never raised into the camera thread")

    print("camera without the hook")
    rec3 = sc.SpinClip(root=tmp, keep=20)
    check(rec3.hook_camera(SimpleNamespace(capture_array=None)) is False, "USB camera: no hook")
    rec3.begin('spin', 'dog_0', 'Elsa', 1)
    for i in range(5):
        rec3.offer_loop_frame(np.zeros((640, 640, 3), np.uint8), time.time())
        rec3.note_boxes([SimpleNamespace(x1=0, y1=0, x2=320, y2=320, confidence=0.9)], (640, 640), None, time.time())
        time.sleep(0.05)
    f3 = Path(rec3.end('no_dog')['folder'])
    rec3.wait_idle()
    i3 = json.load(open(f3 / 'clip.json'))
    r3 = list(csv.DictReader(open(f3 / 'frames.csv')))
    check(i3['source'] == 'detection_loop' and i3['frames_saved'] == 5 and sum(1 for r in r3 if r['box_w']) == 5,
          "falls back to the detection loop's frames, boxes matched by time")

    print("keeping the last 20")
    for p in list(tmp.iterdir()):
        shutil.rmtree(p)
    for i in range(23):
        p = tmp / f"2026-12-27_19{i:02d}00_spin_1_{i:012d}"
        (p / 'frames').mkdir(parents=True)
        (p / 'clip.json').write_text('{}')
    (tmp / 'KEEPME_notes').mkdir()
    rec4 = sc.SpinClip(root=tmp, keep=20)
    rec4.begin('spin', 'dog_0', 'Elsa', 1, now=time.time())
    rec4.end('timeout')
    rec4.wait_idle()
    clips = sorted(p.name for p in tmp.iterdir() if (p / 'clip.json').exists())
    check(len(clips) == 20, f"20 clips are kept ({len(clips)})")
    check(clips[0].endswith('000000000004') and (tmp / 'KEEPME_notes').exists(),
          "the oldest go first; folders that are not clips are left alone")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
