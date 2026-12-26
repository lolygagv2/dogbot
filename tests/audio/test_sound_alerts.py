#!/usr/bin/env python3
"""sound_alert listener (relay brief 2026-12-26).

Fake classifier / emitter / clock, synthetic audio. Checks: nothing while
auto_checks.sound_alerts is false or unknown; whine / whimper / howl / yelp /
growl from dog context + pitch shape; a bark is never sent (not even as
loud_noise); loud_noise only from the volume threshold (min_db, null =
default); the `sounds` filter (empty = all, whine<->whimper neighbours);
min_confidence; one per label per 30 s and 10 s between any two; the four
listening modes and data.mode; windows overlapping WIM-Z's own speech /
music / push-to-talk / treat motor are dropped; the event row and its wire
form (dog_id = selected dog or null); the auto_checks setting per dog
(validation, merge with no dog selected, cache round trip).

Run: /home/morgan/dogbot/env_new/bin/python tests/audio/test_sound_alerts.py
Standalone (no pytest, no microphone).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ['WIMZ_DATA_ROOT'] = tempfile.mkdtemp(prefix='soundalert_')

# RemoteSettings.apply() announces on the local WebSocket server and reads
# the treat policy. Building either one for real builds the mission engine
# and the DispenserService (TMC2209 UART + GPIO): a test must not touch the
# motor driver, so both are faked.
import types  # noqa: E402
_tp = types.ModuleType('services.reward.treat_policy')
_tp.get_treat_policy = lambda: types.SimpleNamespace(get_settings=lambda: {})
sys.modules['services.reward.treat_policy'] = _tp
_ws = types.ModuleType('api.ws')
_ws.get_websocket_server = lambda: types.SimpleNamespace(broadcast_event_threadsafe=lambda *a, **k: None)
sys.modules['api.ws'] = _ws

from ai import dog_sound_mapper as mapper  # noqa: E402
import services.perception.sound_alerts as sa  # noqa: E402

FAILS = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


SR = 16000
N = sa.WINDOW
RNG = np.random.default_rng(7)


def tone(freq, start_s, dur_s, amp=0.05, harmonics=3):
    """A pitched burst (fundamental + harmonics) in an otherwise near-silent window."""
    x = RNG.normal(0, 0.0003, N).astype(np.float32)
    a, b = int(start_s * SR), min(N, int((start_s + dur_s) * SR))
    t = np.arange(b - a) / SR
    sig = sum(np.sin(2 * np.pi * freq * (h + 1) * t) / (h + 1) for h in range(harmonics))
    env = np.minimum(1.0, np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / (0.01 * SR))
    x[a:b] += (amp * sig * env).astype(np.float32)
    return x


def add(*xs):
    return np.sum(xs, axis=0).astype(np.float32)


def rumble(amp=0.05):
    """Sustained low noise (below 500 Hz), no clear high pitch."""
    spec = np.fft.rfft(RNG.normal(0, 1, N))
    spec[np.fft.rfftfreq(N, 1 / SR) > 300] = 0
    x = np.fft.irfft(spec, N)
    return (amp * x / np.abs(x).max()).astype(np.float32)


def bang(amp=0.6):
    x = RNG.normal(0, 0.0003, N).astype(np.float32)
    x[4000:8000] += (amp * RNG.normal(0, 0.5, 4000)).astype(np.float32)
    return np.clip(x, -1, 1)


WHINE = tone(900, 0.2, 0.42)
HOWL = tone(600, 0.05, 0.88)
WHIMPER = add(tone(1000, 0.10, 0.10), tone(1100, 0.40, 0.10), tone(950, 0.70, 0.10)) / 1.0
YELP = tone(1200, 0.4, 0.09, amp=0.2)
DOG = {'Dog': 0.7, 'Domestic animals, pets': 0.7}


class FakeYamnet:
    def __init__(self):
        self.scores, self.calls = {}, 0

    def window_scores(self, x, names):
        self.calls += 1
        return {n: float(self.scores.get(n, 0.0)) for n in names}


class FakeEmitter:
    def __init__(self):
        self.rows = []

    def emit(self, event_type, data, **kw):
        row = {'type': event_type, 'data': dict(data), **kw}
        self.rows.append(row)
        return row


class World:
    def __init__(self):
        self.t = 1000.0
        self.settings = {'sound_alerts': True, 'sounds': [], 'min_confidence': 0.6, 'min_db': None}
        self.mode, self.asleep, self.busy, self.dog = 'idle', False, False, 'dog-uuid-1'
        self.y, self.em = FakeYamnet(), FakeEmitter()
        self.svc = sa.SoundAlertService(
            classifier=self.y, emitter=self.em, settings_fn=lambda: self.settings,
            mode_fn=lambda: self.mode, asleep_fn=lambda: self.asleep,
            speaker_busy_fn=lambda: self.busy, selected_dog_fn=lambda: self.dog,
            clock=lambda: self.t, wall_clock=lambda: 1766772000.0)

    def hear(self, x, scores=None, advance=60.0):
        self.t += advance
        self.y.scores = dict(scores if scores is not None else DOG)
        before = len(self.em.rows)
        self.svc.process_window(x)
        return self.em.rows[before]['data'] if len(self.em.rows) > before else None


# ---------------------------------------------------------------- features
f = mapper.acoustic_features(WHINE)
check(0.30 <= f['longest_run_s'] <= 0.50 and 800 < (f['f0_hz'] or 0) < 1000, f"whine tone: one voiced run at its pitch {f}")
f = mapper.acoustic_features(RNG.normal(0, 0.05, N).astype(np.float32))
check(f['voiced_s'] <= 0.06, f"white noise is not voiced ({f['voiced_s']} s)")
f = mapper.acoustic_features(rumble())
check(f['low_active_s'] >= 0.5 and f['voiced_s'] <= 0.1, f"rumble: low-band energy, no high pitch {f}")
check(mapper.acoustic_features(np.zeros(N, dtype=np.float32))['voiced_s'] == 0.0, "silence gives empty features")

# ---------------------------------------------------------------- labels
w = World()
d = w.hear(WHINE)
check(d is not None and d['label'] == 'whine', f"sustained high tone + dog context -> whine ({d})")
check(d is not None and set(d) == {'label', 'confidence', 'peak_db', 'mode'}, "data has exactly label, confidence, peak_db, mode")
check(d is not None and 0.6 <= d['confidence'] <= 1.0 and d['mode'] == 'idle' and -40 < d['peak_db'] < -20,
      f"confidence / mode / peak_db (dBFS as captured) plausible ({d})")
d = w.hear(HOWL)
check(d is not None and d['label'] == 'howl', f"one long lower tone -> howl ({d})")
d = w.hear(WHIMPER)
check(d is not None and d['label'] == 'whimper', f"short broken high bursts -> whimper ({d})")
d = w.hear(YELP, {**DOG, 'Yip': 0.2})
check(d is not None and d['label'] == 'yelp', f"single short high burst -> yelp ({d})")
d = w.hear(rumble(), {**DOG, 'Growling': 0.3})
check(d is not None and d['label'] == 'growl', f"low rumble + Growling -> growl ({d})")
d = w.hear(HOWL, {'Chicken, rooster': 0.8, 'Animal': 0.9})
check(d is not None and d['label'] == 'howl', f"howl that YAMNet calls a rooster (no Dog) is still a howl ({d})")
d = w.hear(HOWL, {'Crying, sobbing': 0.6, 'Speech': 0.9})
check(d is None, "crying under dominant speech (TV) is not a dog sound")
d = w.hear(RNG.normal(0, 0.002, N).astype(np.float32), {'Dog': 0.7})
check(d is None, "dog context with no pitched sound (panting, collar) sends nothing")

# ---------------------------------------------------------------- bark never sent
w = World()
d = w.hear(add(tone(500, 0.1, 0.12, amp=0.3), tone(520, 0.5, 0.12, amp=0.3)), {**DOG, 'Bark': 0.6, 'Bow-wow': 0.4, 'Yip': 0.15})
check(d is None and w.svc.stats['barks_ignored'] == 1, "bark: nothing sent")
w.settings['min_db'] = -60
d = w.hear(bang(), {**DOG, 'Bark': 0.6})
check(d is None, "a loud bark is not sent as loud_noise either")
d = w.hear(bang(), {'Dog': 0.5})
check(d is None, "a loud dog sound that fits no label (under-scored bark) is not loud_noise")

# ---------------------------------------------------------------- loud_noise
w = World()
d = w.hear(bang(), {'Glass': 0.8})
check(d is not None and d['label'] == 'loud_noise' and d['peak_db'] >= sa.DEFAULT_MIN_DB,
      f"min_db null -> default {sa.DEFAULT_MIN_DB} dBFS; loud bang -> loud_noise ({d})")
d = w.hear(bang(amp=0.02), {'Glass': 0.8})
check(d is None, "the same bang below the threshold sends nothing")
w.settings['min_db'] = -50
d = w.hear(bang(amp=0.02), {'Glass': 0.8})
check(d is not None and d['label'] == 'loud_noise', "min_db from the relay lowers the threshold")
w.settings.update(min_db=-60, sounds=['whine', 'howl'])
check(w.hear(bang(), {'Glass': 0.8}) is None, "loud_noise not in sounds -> not sent")
w.settings['sounds'] = ['loud_noise']
check(w.hear(WHINE) is None, "sounds=[loud_noise]: a quiet whine is not sent")

# ---------------------------------------------------------------- sounds / min_confidence
w = World()
w.settings['sounds'] = ['howl', 'growl']
check(w.hear(WHINE) is None, "sounds=[howl, growl]: whine not sent")
w.settings['sounds'] = ['whimper']
d = w.hear(WHINE)
check(d is not None and d['label'] == 'whimper', f"only whimper asked for: a whine counts as its neighbour ({d})")
w.settings['sounds'] = ['Whine ']
d = w.hear(WHINE)
check(d is not None and d['label'] == 'whine', "labels in sounds are matched lower case, trimmed")
w.settings.update(sounds=[], min_confidence=0.99)
check(w.hear(WHINE) is None, "min_confidence 0.99 blocks it")
w.settings['min_confidence'] = 0.6
check(w.hear(WHINE, {'Dog': 0.2}) is None, "weak dog evidence stays under min_confidence 0.6")

# ---------------------------------------------------------------- off / unknown
w = World()
for val in (None, {}, {'sound_alerts': False, 'sounds': []}, {'sound_alerts': 'yes'}):
    w.settings = val
    w.hear(WHINE)
check(not w.em.rows and w.y.calls == 0, "sound_alerts false / missing / never received: nothing sent, classifier not run")
check(w.svc._why_not_listening() == 'sound_alerts off', "capture stays closed while off")
w.settings = {'sound_alerts': True}
d = w.hear(WHINE)
check(d is not None and sa.normalise_auto_checks(w.settings)['min_confidence'] == sa.DEFAULT_MIN_CONFIDENCE,
      "only sound_alerts:true -> all labels, robot defaults")

# ---------------------------------------------------------------- modes
w = World()
seen = []
for mode in ('idle', 'silent_guardian', 'coach', 'mission', 'manual'):
    w.mode = mode
    d = w.hear(WHINE)
    seen.append((mode, d['mode'] if d else None))
check(seen == [('idle', 'idle'), ('silent_guardian', 'silent_guardian'), ('coach', 'coach'),
               ('mission', 'mission'), ('manual', None)], f"listens in the four modes, not manual; data.mode set ({seen})")
w.mode, w.asleep = 'idle', True
check(w.svc._why_not_listening() == 'asleep', "mic is released while asleep")
w.asleep, w.mode = False, 'manual'
check(w.svc._why_not_listening() == 'mode manual', "mic is released in manual")
w.mode = 'coach'
check(w.svc._why_not_listening() is None, "listening again after the mode change, nothing to restart")

# ---------------------------------------------------------------- rate limits
w = World()
check(w.hear(WHINE) is not None, "first whine sent")
check(w.hear(WHINE, advance=29.0) is None, "same label 29 s later: not sent")
check(w.hear(WHINE, advance=1.5) is not None, "same label after 30 s: sent")
check(w.hear(HOWL, advance=5.0) is None, "another label 5 s after an event: not sent (one sound, one alert)")
check(w.hear(HOWL, advance=6.0) is not None, "another label after 10 s: sent")
check(w.svc.stats['rate_limited'] == 2 and w.svc.stats['sent'] == 3, "rate-limit counters")

# ---------------------------------------------------------------- own noise
w = World()
w.busy = True
check(w.hear(WHINE) is None, "speaker busy (speech / music): window dropped")
w.busy = False
check(w.hear(WHINE, advance=0.5) is None, "window that still overlaps the end of our sound: dropped")
check(w.hear(WHINE, advance=1.5) is not None, "first clean window after our sound: heard")
w = World()
w.t += 60
w.svc.pause(3.0, 'speaker')
check(w.hear(WHINE, advance=2.0) is None and w.hear(WHINE, advance=1.5) is None, "pause(3 s): dropped during and just after")
check(w.hear(WHINE, advance=1.0) is not None, "heard again once a whole window is clear of the pause")
w = World()
w.t += 60
w.svc.pause(15.0, 'ptt')
w.t += 2.0
w.svc.release('ptt', 0.5)
check(w.hear(WHINE, advance=1.0) is None, "push-to-talk released: its tail still drops the window")
check(w.hear(WHINE, advance=1.0) is not None, "push-to-talk hold ends at release + tail, not at its 15 s ceiling")
w = World()
w.t += 60
w.svc.set_motor(True)
check(w.hear(WHINE, advance=2.0) is None, "treat motor running: dropped")
w.svc.set_motor(False)
check(w.hear(WHINE, advance=1.5) is None, "treats still rattling just after the motor stops: dropped")
check(w.hear(WHINE, advance=1.0) is not None, "heard again after the motor tail")
w = World()
w.svc.set_motor(True)
check(w.hear(WHINE, advance=sa.MOTOR_STUCK_S + 5) is not None, "a motor flag stuck on for over a minute does not deafen the listener")
check(w.svc.stats['dropped_own_noise'] == 0 and World().svc.stats['windows'] == 0, "counters start clean")

# module hooks never create the service and never raise
sa._instance = None
sa.note_own_sound(2.0)
sa.note_own_sound_ended('ptt', 0.5)
sa.note_treat_motor(True)
check(sa.peek_sound_alert_service() is None, "noise hooks are no-ops before the service exists")

# ---------------------------------------------------------------- event row + wire
w = World()
w.hear(WHINE)
row = w.em.rows[-1]
check(row['type'] == 'sound_alert' and row['dog_id'] == 'dog-uuid-1' and row['resolve_dog'] is False
      and row['id_method'] == 'owner_selected' and row['ts'] == 1766772000.0,
      "event: type sound_alert, dog_id = the selected dog, ts = when it was heard")
w.dog = None
w.hear(WHINE)
row = w.em.rows[-1]
check(row['dog_id'] is None and row['id_method'] == 'none', "no dog selected -> dog_id null")

from services.cloud.event_emitter import EVENT_TYPES, RelayEventEmitter  # noqa: E402
from services.cloud.relay_client import RelayClient  # noqa: E402
check('sound_alert' in EVENT_TYPES, "sound_alert is a known event type")
em = RelayEventEmitter()
em._device_id = 'wimz_test'
for dog in ('dog-uuid-1', None):
    ev = em.build('sound_alert', {'label': 'whine', 'confidence': 0.82, 'peak_db': -14.2, 'mode': 'idle'},
                  dog_id=dog, resolve_dog=False, id_method='owner_selected' if dog else 'none', ts=1766772000.0)
    wire = RelayClient._wire_event(ev)
    check(wire is not None and wire['type'] == 'sound_alert' and 'dog_id' in wire and wire['dog_id'] == dog
          and wire['ts'].endswith('Z') and wire['event_id']
          and {k: wire['data'][k] for k in ('label', 'confidence', 'peak_db', 'mode')}
          == {'label': 'whine', 'confidence': 0.82, 'peak_db': -14.2, 'mode': 'idle'},
          f"wire row for dog_id={dog!r} is sendable: {json.dumps(wire)[:160]}")

# ---------------------------------------------------------------- auto_checks setting
from services.cloud.remote_settings import RemoteSettings, KNOWN_KEYS  # noqa: E402


class FakeStore:
    def __init__(self):
        self.kv = {}

    def get_setting(self, k):
        return self.kv.get(k)

    def set_setting(self, k, v):
        self.kv[k] = v


store = FakeStore()
rs = RemoteSettings()
rs._store = store
check('auto_checks' in KNOWN_KEYS and rs.get_auto_checks('a') is None, "auto_checks never received -> None (off)")
wrapped = {'key': 'auto_checks', 'version': 3, 'updated_by': 'owner',
           'value': {'sg_photo': False, 'sound_alerts': True, 'sounds': ['whine', 'howl'],
                     'min_confidence': 0.6, 'min_db': None, 'cooldown_s': 600, 'daily_max': 10}}
r = rs.apply({'auto_checks': wrapped}, source='relay_get', dog_id='a')
check(r['applied'] == ['auto_checks'] and rs.get_auto_checks('a')['sounds'] == ['whine', 'howl']
      and rs.get()['_versions']['auto_checks'] == 3, "GET shape {key, value, version} applied for dog a")
rs.apply({'auto_checks': {'sound_alerts': False, 'sounds': []}}, source='relay_push', dog_id='b', version=1)
check(rs.get_auto_checks('b')['sound_alerts'] is False and rs.get_auto_checks('a')['sound_alerts'] is True,
      "settings_updated for dog b does not change dog a")
check(sa.normalise_auto_checks(rs.get_auto_checks(None)) ==
      {'enabled': True, 'sounds': ['whine', 'howl'], 'min_confidence': 0.6, 'min_db': sa.DEFAULT_MIN_DB},
      "no dog selected: the one dog with sound_alerts on applies")
rs.apply({'auto_checks': {'sound_alerts': True, 'sounds': [], 'min_confidence': 0.4, 'min_db': -30}},
         source='relay_push', dog_id='b')
m = rs.get_auto_checks(None)
check(m == {'sound_alerts': True, 'sounds': [], 'min_confidence': 0.4, 'min_db': None},
      f"no dog selected, two dogs on: all labels (one asks for all), lowest confidence, default min_db ({m})")
check(rs.get_auto_checks('unknown-dog') == m, "a selected dog the relay sent nothing for falls back to the merge")
for bad, why in (({'sound_alerts': 'yes'}, 'sound_alerts not bool'), ({'sounds': 'whine'}, 'sounds not a list'),
                 ({'min_confidence': 2}, 'min_confidence out of range'), ({'min_db': 'loud'}, 'min_db not a number'),
                 ('on', 'not an object')):
    r = rs.apply({'auto_checks': bad}, source='relay_push', dog_id='a')
    check('auto_checks' in r['rejected'] and rs.get_auto_checks('a')['sounds'] == ['whine', 'howl'],
          f"rejected ({why}); previous value kept")
rs2 = RemoteSettings()
rs2._store = store
check(rs2.load_cached() and rs2.get_auto_checks('a')['sounds'] == ['whine', 'howl']
      and rs2.get_auto_checks('b')['min_db'] == -30, "per-dog auto_checks survive a restart (cache)")
rs.apply({'auto_checks': {'sound_alerts': False}}, source='relay_push', dog_id='a')
rs.apply({'auto_checks': {'sound_alerts': False}}, source='relay_push', dog_id='b')
check(sa.normalise_auto_checks(rs.get_auto_checks(None))['enabled'] is False, "all dogs off -> off")

print()
print('FAILED: ' + '; '.join(FAILS) if FAILS else 'ALL PASS')
sys.exit(1 if FAILS else 0)
