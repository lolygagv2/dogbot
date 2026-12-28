#!/usr/bin/env python3
"""
Listening page for the bark check's clips (api/server.py, /debug/bark-clips):
off unless the setting is true, newest first, a clip is served as WAV, and one
mark = one line in labels.csv. Uses a temporary folder, never the real clips.

    env_new/bin/python tests/api/test_bark_clips_page.py
"""
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import asyncio  # noqa: E402
from fastapi import HTTPException  # noqa: E402
import api.server as srv  # noqa: E402
from core.audio import bark_check as bc  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {msg}")
    else:
        FAIL += 1
        print(f"  FAIL {msg}")


tmp = Path(tempfile.mkdtemp())
srv._bark_clip_dir = lambda: tmp
enabled = {'on': False}
srv._bark_review_enabled = lambda: enabled['on']
for i, (name, is_bark) in enumerate((('20261228T010000_bark_0.61.wav', True), ('20261228T010500_notbark_0.02.wav', False))):
    bc.write_wav(tmp / name, np.zeros(48000, dtype=np.float32))
    with open(tmp / 'bark_checks.jsonl', 'a') as f:
        f.write(json.dumps({'time': f'2026-12-28T01:0{i * 5}:00+00:00', 'clip': name, 'is_bark': is_bark, 'mode': 'silent_guardian',
                            'own_noise': 'none', 'peak_db': -12.3, 'bark_score_max': 0.61 if is_bark else 0.02,
                            'top_other_label': 'Speech'}) + '\n')
def call(fn, *a):
    """(status, result) of one handler, as the web server would answer."""
    try:
        return 200, asyncio.run(fn(*a))
    except HTTPException as e:
        return e.status_code, None


A, B = '20261228T010000_bark_0.61.wav', '20261228T010500_notbark_0.02.wav'
check(call(srv.debug_bark_clips)[0] == 404 and call(srv.debug_bark_clip_audio, A)[0] == 404
      and call(srv.debug_bark_clip_label, {'file': A, 'label': 'N'})[0] == 404,
      "setting false: the page, the audio and the marks all answer 404")
enabled['on'] = True
st, r = call(srv.debug_bark_clips)
body = r.body.decode()
check(st == 200 and r.media_type == 'text/html', "setting true: the page is served")
check(body.index('20261228T010500_notbark') < body.index('20261228T010000_bark'), "newest clip first")
check(all(k in body for k in ('own noise', 'peak dB', 'bark score max', 'top other', "today's verdict", "k==='b'", 'ArrowDown')),
      "columns, play button and the B / N / U / arrow keys are in the page")
st, a = call(srv.debug_bark_clip_audio, A)
check(st == 200 and a.media_type == 'audio/wav' and Path(a.path).read_bytes()[:4] == b'RIFF' and os.path.getsize(a.path) == 96044,
      "a clip is served as a 3 s WAV the browser can play")
check(call(srv.debug_bark_clip_audio, '../../wimz.db')[0] == 404 and call(srv.debug_bark_clip_audio, 'nothere.wav')[0] == 404,
      "only saved clips are served")
check(not (tmp / 'labels.csv').exists(), "no labels file before the first mark")
st, p = call(srv.debug_bark_clip_label, {'file': B, 'label': 'N'})
rows = list(csv.reader(open(tmp / 'labels.csv')))
check(st == 200 and rows[0] == ['file', 'label', 'marked_at'] and len(rows) == 2
      and rows[1][:2] == [B, 'N'] and rows[1][2].endswith('Z'),
      "pressing N adds one line: file,label,marked_at")
call(srv.debug_bark_clip_label, {'file': A, 'label': 'B'})
check(len(list(csv.reader(open(tmp / 'labels.csv')))) == 3, "each further mark adds one more line")
check(call(srv.debug_bark_clip_label, {'file': A, 'label': 'X'})[0] == 400
      and call(srv.debug_bark_clip_label, {'file': 'nothere.wav', 'label': 'B'})[0] == 400,
      "other labels and unknown files are refused")
check('"label": "N"' in call(srv.debug_bark_clips)[1].body.decode(), "the page shows the marks already made")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
