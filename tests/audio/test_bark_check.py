#!/usr/bin/env python3
"""
Real-bark check on the bark detector's gate events (core/audio/bark_check.py):
practice changes nothing, live drops a sound that is not a bark, off does
nothing, a broken check lets the sound through. No microphone: a fake
classifier, plus the saved speak clips through the real YAMNet when present.

    env_new/bin/python tests/audio/test_bark_check.py
"""
import glob
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from core.audio import bark_check as bc  # noqa: E402
from core.audio.bark_detector import BarkDetector  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {msg}")
    else:
        FAIL += 1
        print(f"  FAIL {msg}")


class Fake:
    """YAMNet stand-in: fixed Bark and Speech scores for every window."""

    def __init__(self, bark, speech):
        self.bark, self.speech = bark, speech

    def available(self):
        return True

    def window_scores(self, x, names):
        return {n: (self.bark if n in ('Bark', 'Bow-wow') else self.speech if n == 'Speech' else 0.0) for n in names}


rng = np.random.default_rng(1)
# short bursts, so the sound mapper's "one long tone = howl" rule does not apply
burst = np.zeros(22050, dtype=np.float32)
_t = np.arange(2500) / 22050.0
for k in (2000, 9000, 16000):          # in the 400-1800 Hz band the detector's own filter wants
    burst[k:k + 2500] = 0.3 * (np.sin(2 * np.pi * 700 * _t) + np.sin(2 * np.pi * 1150 * _t)) + rng.normal(0, 0.02, 2500)
CHUNKS = [burst.copy() for _ in range(3)]
tmp = Path(tempfile.mkdtemp())

print("the check")
x = bc.to_16k(CHUNKS, 22050)
check(len(x) == 48000 and x.dtype == np.float32, "last 3 s of the detector's audio, at 16 kHz")
r = bc.check(CHUNKS, 22050, classifier=Fake(0.6, 0.1), mode='practice', clip_dir=tmp)
check(r['is_bark'] and not r['drop'] and r['windows'] == 9, "a bark: 9 windows scored, kept")
r = bc.check(CHUNKS, 22050, classifier=Fake(0.02, 0.9), mode='practice', clip_dir=tmp)
check(not r['is_bark'] and not r['drop'], "practice: a voice is noted as not a bark but is kept")
r = bc.check(CHUNKS, 22050, classifier=Fake(0.02, 0.9), mode='live', clip_dir=tmp)
check(not r['is_bark'] and r['drop'], "live: a voice is dropped")
r = bc.check(CHUNKS, 22050, classifier=Fake(0.4, 0.9), mode='live', clip_dir=tmp)
check(r['drop'], "live: a bark score below the voice / TV score is dropped (same rule as speak)")
r = bc.check(CHUNKS, 22050, classifier=Fake(0.2, 0.0), mode='live', clip_dir=tmp)
check(r['drop'], "live: a bark score under 0.30 is dropped")
r = bc.check(CHUNKS, 22050, classifier=Fake(0.6, 0.1), mode='live', clip_dir=tmp)
check(r['is_bark'] and not r['drop'], "live: a bark is kept")
check(bc.check(CHUNKS, 22050, classifier=Fake(0.0, 0.9), mode='off', clip_dir=tmp) is None, "off: nothing runs")


class Broken(Fake):
    def window_scores(self, x, names):
        raise RuntimeError("no model")


check(bc.check(CHUNKS, 22050, classifier=Broken(0, 0), mode='live', clip_dir=tmp) is None,
      "a check that cannot score lets the sound through")
rows = [json.loads(l) for l in open(tmp / 'bark_checks.jsonl')]
check(len(rows) == 6 and len(list(tmp.glob('*.wav'))) >= 1 and all((tmp / r['clip']).is_file() for r in rows),
      "every checked sound has a line in the notes and its audio saved")
check('were barks' in bc.report(tmp), "report counts barks and other sounds")

print("inside the bark detector")


def run_detector(fake, mode):
    """Loud chunk, quiet chunk, quiet chunk: the gate reports one bark."""
    seen = {}
    orig = bc.check

    def patched(chunks, rate, extra=None, **kw):
        seen['res'] = orig(chunks, rate, extra=extra, classifier=fake, mode=mode, clip_dir=tmp, **kw)
        return seen['res']
    bc.check = patched
    try:
        d = BarkDetector(enable_emotion=False)
        d.is_running = True
        out, t = [], 1_000_000
        for energy in (0.5, 0.01, 0.01, 0.01):
            out.append(d.process_audio(burst.copy(), energy, timestamp_ms=t))
            t += 1000
    finally:
        bc.check = orig
    return [e for e in out if e is not None], seen.get('res')


ev, res = run_detector(Fake(0.6, 0.1), 'live')
check(len(ev) == 1 and res['is_bark'], "live: a real bark still comes out of the detector")
ev, res = run_detector(Fake(0.02, 0.9), 'live')
check(len(ev) == 0 and res['drop'], "live: a loud voice no longer comes out as a bark")
ev, res = run_detector(Fake(0.02, 0.9), 'practice')
check(len(ev) == 1 and not res['is_bark'], "practice: the same voice still comes out, as before")
ev, res = run_detector(Broken(0, 0), 'live')
check(len(ev) == 1, "live, check broken: the sound comes out as before")

print("record fields, raw clip, folder cap (brief 2026-12-28, N1 / N2)")
import wave  # noqa: E402
from core.audio import own_noise  # noqa: E402


class Vec:
    """Stand-in with all 521 answers: Bark 0.6, Dog 0.5, Speech 0.2 in every window."""
    labels = ['Speech', 'Dog', 'Bark', 'Yip', 'Howl', 'Bow-wow', 'Growling', 'Whimper (dog)', 'Music', 'Singing', 'Clapping']
    _name_index = None

    def __init__(self, **sc):
        self.sc = {'Bark': 0.6, 'Dog': 0.5, 'Speech': 0.2, **sc}

    def available(self):
        return True

    def window_vector(self, x):
        return np.array([self.sc.get(n, 0.0) for n in self.labels], dtype=np.float32)


tmp2 = Path(tempfile.mkdtemp())
own_noise.reset()
NOW = 1_800_000_000.0
own_noise.note('music', 30.0, now=NOW - 10)
own_noise.set_active('dispenser', True, now=NOW - 2.0)
own_noise.set_active('dispenser', False, now=NOW - 1.5)
own_noise.note('cue', 1.0, now=NOW - 20)                       # before the clip: must not show
raw = [c / 30.0 for c in CHUNKS]                               # the microphone before the 30x gain
r = bc.check(CHUNKS, 22050, classifier=Vec(Clapping=0.45), mode='practice', clip_dir=tmp2, now=NOW,
             raw_chunks=raw, raw_rate=22050, started=NOW - 3.0,
             extra={'mode': 'silent_guardian', 'peak_energy': 0.25, 'gain': 30.0})
check(r['is_bark'] and r['bark_score_max'] == 0.6 and r['bark_score_mean'] == 0.6, "bark_score_mean / _max from Dog, Bark, Yip, Bow-wow, Howl")
check(r['top_other_label'] == 'Clapping' and r['top_other_score'] == 0.45, "top_other is the strongest class outside the dog group")
check(r['mode'] == 'silent_guardian' and r['check_mode'] == 'practice', "mode is the robot's mode (the check's own setting is check_mode)")
check(r['own_noise'] == 'music+dispenser', f"own_noise in the clip's 3 seconds, in the fixed order ({r['own_noise']})")
check(r['peak_db'] == round(20 * np.log10(0.25), 1), "peak_db is the gate's loudness, as bark_episode reports it")
with wave.open(str(tmp2 / r['clip'])) as w:
    saved = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    check(w.getframerate() == 16000 and w.getnchannels() == 1 and w.getnframes() == 48000, "saved clip: 16 kHz mono, 3 seconds")
check(r['clip_signal'] == 'raw_mic' and abs(np.abs(saved).max() - np.abs(bc.to_16k(raw, 22050)).max()) < 0.01,
      "saved clip is the microphone before the gain, not the scored signal")
rec = [json.loads(l) for l in open(tmp2 / 'bark_checks.jsonl')][-1]
check(all(k in rec for k in ('mode', 'own_noise', 'peak_db', 'bark_score_mean', 'bark_score_max', 'top_other_label', 'top_other_score')),
      "the record has the seven new fields")
r2 = bc.check(CHUNKS, 22050, classifier=Vec(Bark=0.1, Dog=0.1, Speech=0.9), mode='practice', clip_dir=tmp2, now=NOW + 5)
check(not r2['is_bark'] and r2['top_other_label'] == 'Speech' and r2['own_noise'] == 'music', "a voice: not a bark, top other Speech")
check(own_noise.speaker_kind('/x/VOICEMP3/talks/default/sit.mp3') == 'cue' and own_noise.speaker_kind('/t/elsa_come.mp3') == 'cue'
      and own_noise.speaker_kind('/t/good_dog.mp3') == 'cue' and own_noise.speaker_kind('/x/wimz/CoachMode.mp3') == 'voice'
      and own_noise.speaker_kind('/x/talks/default/no.mp3') == 'voice' and own_noise.speaker_kind('/x/songs/default/a.mp3') == 'music',
      "speaker files: cue words and reward sounds = cue, other lines = voice, songs = music")
own_noise.reset()
check(own_noise.during(NOW - 3, NOW) == 'none', "nothing noted: own_noise is none")
capdir = Path(tempfile.mkdtemp())
for i in range(10):
    f = capdir / f"{i:02d}.wav"
    f.write_bytes(b'0' * 1000)
    os.utime(f, (NOW - 100 + i, NOW - 100 + i))
os.utime(capdir / '00.wav', (NOW - 8 * 86400, NOW - 8 * 86400))
gone = bc.prune(capdir, NOW, max_bytes=5000)
left = sorted(p.name for p in capdir.glob('*.wav'))
check(gone == 5 and left == ['05.wav', '06.wav', '07.wav', '08.wav', '09.wav'], "older than 7 days deleted, then the oldest until under the cap")

print("T1: on practice the detector gives Silent Guardian the same barks as with the check off")
from core.bark_frequency_tracker import BarkFrequencyTracker  # noqa: E402


def recorded_run(mode, fake):
    """A recorded stretch of sound (loud / quiet chunks) through the detector."""
    orig = bc.check
    bc.check = lambda chunks, rate, extra=None, **kw: orig(chunks, rate, extra=extra, classifier=fake, mode=mode,
                                                         clip_dir=tmp, **kw)
    try:
        d = BarkDetector(enable_emotion=False)
        d.is_running = True
        energies = [0.5, 0.01, 0.01, 0.01, 0.3, 0.01, 0.01, 0.4, 0.4, 0.4, 0.01, 0.01, 0.01, 0.25, 0.01, 0.01, 0.01]
        out, t = [], 2_000_000
        for i, e in enumerate(energies):
            ev = d.process_audio(burst.copy(), e, timestamp_ms=t)
            if ev is not None:
                out.append((i, ev.distance, ev.peak_energy, ev.duration_ms))
            t += 1000
    finally:
        bc.check = orig
    return out


def interventions(events):
    """Silent Guardian's first-action rule on tb5: 2 barks within 60 s."""
    tr, starts = BarkFrequencyTracker(window_seconds=60), []
    for i, *_ in events:
        tr.record_bark('unknown')
        if tr.check_threshold('unknown', 2):
            starts.append(i)
    return starts


off = recorded_run('off', Fake(0.02, 0.9))
for name, fake in (('every sound scored as a voice', Fake(0.02, 0.9)), ('every sound scored as a bark', Fake(0.6, 0.1))):
    prac = recorded_run('practice', fake)
    check(len(off) >= 3 and prac == off, f"practice, {name}: same {len(off)} barks at the same moments as with the check off")
    check(interventions(prac) == interventions(off) and interventions(off), "and Silent Guardian's rule starts at the same sound")
live = recorded_run('live', Fake(0.02, 0.9))
check(live == [], "(live would differ: every one of those sounds dropped - not switched on)")

print("N3: bark_episode fields")
from services.cloud.behavior_events import BehaviorEventService  # noqa: E402
f = BehaviorEventService.check_fields([
    {'is_bark': True, 'bark_score_max': 0.7, 'top_other_label': 'Speech', 'top_other_score': 0.1, 'own_noise': 'none', 'mode': 'silent_guardian'},
    {'is_bark': False, 'bark_score_max': 0.1, 'top_other_label': 'Clapping', 'top_other_score': 0.8, 'own_noise': 'music', 'mode': 'silent_guardian'},
    {'is_bark': True, 'bark_score_max': 0.5, 'top_other_label': 'Animal', 'top_other_score': 0.3, 'own_noise': 'none', 'mode': 'silent_guardian'}],
    'silent_guardian')
check(f == {'bark_score': 0.5, 'bark_score_max': 0.7, 'top_other_label': 'Clapping', 'top_other_score': 0.8,
            'mode': 'silent_guardian', 'barks_confirmed': 2, 'barks_own_noise': 1}, "the seven fields from the episode's sounds")
check(BehaviorEventService.check_fields([], 'idle') == {}, "no checked sound: nothing added")

clips = sorted(glob.glob('/data/media/speak_clips/*.wav'))
if clips:
    print("saved speak clips through the real YAMNet, as the bark detector hears them (gain 30, clipped)")
    from scipy import signal
    from ai.yamnet_classifier import get_yamnet, read_wav_mono16k
    y = get_yamnet()
    for f in clips:
        x = read_wav_mono16k(f)
        a = np.clip(signal.resample_poly(x, 441, 160) * 30, -1, 1)
        b = signal.resample(a, int(len(a) / 2)).astype(np.float32)
        r = bc.check([b], 22050, classifier=y, mode='practice', clip_dir=tmp)
        want = '_success_' in f
        if r is not None and ('_success_' in f or '_timeout_' in f):
            check(r['is_bark'] == want, f"{os.path.basename(f)}: {'bark' if want else 'not a bark'} (bark {r['max_bark']})")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
