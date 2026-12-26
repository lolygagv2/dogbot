#!/usr/bin/env python3
"""listen_after conversation after a play_sound clip (relay brief 2026-12-26).

Fake mic / speaker / light / relay / classifier; no hardware, no network.
Checks: nothing happens without listen_after; beep + light + mic only after
the clip has finished; no speech -> light off, nothing sent; barking and
music do not count as speech; speech is recorded to ~1 s of silence, capped
at 30 s, sent as a 16 kHz mono WAV with file / conversation_id / dog_id (left
out when no dog is selected); reply audio is played unless null;
listen_again repeats with listen_seconds and the same conversation_id; cancel
on sleep, mode change, another clip, lost connection; HTTP error -> stop, no
retry; the recording is never written to disk.

Run: /home/morgan/dogbot/env_new/bin/python tests/media/test_agent_conversation.py
"""
import io
import os
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import services.media.agent_conversation as ac  # noqa: E402

FAILS = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


SR = ac.SAMPLE_RATE
RNG = np.random.default_rng(3)


def quiet(s):
    return RNG.normal(0, 0.0005, int(s * SR)).astype(np.float32)


def speech(s):                      # broadband, loud: the fake classifier calls this Speech
    return RNG.normal(0, 0.1, int(s * SR)).astype(np.float32)


def tone(s, hz):                    # 3 kHz = "bark", 5 kHz = "music" for the fake classifier
    t = np.arange(int(s * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


class FakeYamnet:
    """Speech when a good part of the window is loud noise; a 3 kHz tone is a
    bark and a 5 kHz tone is music (both with some Speech score under them)."""

    def window_scores(self, x, names):
        x = np.asarray(x, dtype=np.float32)
        out = {n: 0.0 for n in names}
        spec = np.abs(np.fft.rfft(x))
        peak_hz = np.fft.rfftfreq(len(x), 1 / SR)[int(spec.argmax())]
        tonal = spec.max() > 20 * np.median(spec)
        if tonal and abs(peak_hz - 3000) < 100:
            out.update({'Bark': 0.9, 'Dog': 0.8, 'Speech': 0.6})
        elif tonal and abs(peak_hz - 5000) < 100:
            out.update({'Music': 0.9, 'Speech': 0.6})
        elif (np.abs(x) > 0.1).mean() > 0.15:
            out['Speech'] = 0.9
        return out


class FakeMic:
    opened = 0

    def __init__(self, audio):
        self.audio, self.pos, self.closed = audio, 0, False

    def open(self):
        FakeMic.opened += 1
        return True

    def read(self, n):
        if self.closed:
            return None
        chunk = self.audio[self.pos:self.pos + n]
        self.pos += n
        if len(chunk) < n:
            chunk = np.concatenate([chunk, quiet((n - len(chunk)) / SR + 0.001)[:n - len(chunk)]])
        w = getattr(self, 'world', None)
        if w is not None:
            w.on_read(self)
        return chunk

    def close(self):
        self.closed = True


class FakePlayer:
    def __init__(self):
        self.log, self.is_busy = [], False

    def busy(self):
        return self.is_busy

    def beep(self, cancelled):
        self.log.append('beep')

    def play_url(self, relay, url, cancelled):
        self.log.append(('play', url))
        return True


class FakeLight:
    def __init__(self, log):
        self.log, self.is_on = log, False

    def on(self):
        self.is_on = True
        self.log.append('light_on')

    def off(self):
        if self.is_on:
            self.log.append('light_off')
        self.is_on = False


class FakeRelay:
    def __init__(self):
        self._connected, self.posts, self.replies, self.fail = True, [], [], None

    def http_sync(self, method, path, *, data=None, timeout=15.0, json_body=None):
        if self.fail == 'raise':
            self.posts.append(None)
            raise TimeoutError('no reply')
        fields = {}
        for opts, _headers, value in data._fields:
            fields[opts['name']] = value
        self.posts.append({'method': method, 'path': path, 'timeout': timeout, 'fields': fields})
        if self.fail:
            return self.fail, {'detail': 'error'}
        return 200, (self.replies.pop(0) if self.replies else {'audio_url': None, 'listen_again': False})


class World:
    def __init__(self, mics):
        self.state = {'mode': 'idle', 'asleep': False}
        self.relay, self.player, self.dog = FakeRelay(), FakePlayer(), 'dog-1'
        self.light = FakeLight(self.player.log)
        self.mics = list(mics)
        self.made = []
        self.hook = None
        self.conv = ac.AgentConversation(
            self.relay, classifier=FakeYamnet(), mic_factory=self._mic, player=self.player,
            light=self.light, state_fn=lambda: dict(self.state), selected_dog_fn=lambda: self.dog,
            sleep=lambda s: None)

    def _mic(self):
        m = FakeMic(self.mics.pop(0) if self.mics else quiet(40))
        m.world = self
        self.made.append(m)
        return m

    def on_read(self, mic):
        if self.hook:
            self.hook(mic)

    def run(self, listen_after={'conversation_id': 'c1', 'seconds': 8, 'turns_left': 5}):
        ok = self.conv.begin(listen_after)
        if ok:
            self.conv._thread.join(20)
        return ok


def wav_info(b):
    with wave.open(io.BytesIO(b), 'rb') as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes() / w.getframerate()


UTT = np.concatenate([quiet(2.0), speech(2.0), quiet(3.0)])

# ---------------------------------------------------------------- no listen_after
w = World([UTT])
for la in (None, {}, {'seconds': 8}, 'yes'):
    check(w.run(la) is False, f"listen_after {la!r}: not started")
check(not w.made and not w.player.log and not w.relay.posts, "without listen_after the mic is never opened, no beep, nothing sent")

# ---------------------------------------------------------------- one turn
w = World([UTT])
w.relay.replies = [{'audio_url': 'https://relay/agent/audio/r1.mp3', 'listen_again': False, 'turns_left': 4}]
check(w.run() is True, "listen_after starts a conversation")
check(w.player.log == ['beep', 'light_on', 'light_off', ('play', 'https://relay/agent/audio/r1.mp3')],
      f"order: beep, light on, (record), light off, reply played ({w.player.log})")
p = w.relay.posts[0]
check(len(w.relay.posts) == 1 and p['method'] == 'POST' and p['path'] == '/agent/utterance' and p['timeout'] == 30.0,
      "one POST /agent/utterance with a 30 s limit")
check(set(p['fields']) == {'file', 'conversation_id', 'dog_id'} and p['fields']['conversation_id'] == 'c1'
      and p['fields']['dog_id'] == 'dog-1', f"multipart fields file, conversation_id, dog_id ({sorted(p['fields'])})")
rate, ch, width, secs = wav_info(p['fields']['file'])
check((rate, ch, width) == (16000, 1, 2), "recording is 16 kHz mono 16-bit WAV")
check(2.5 <= secs <= 4.2, f"recorded the 2 s of speech plus about 1 s of silence, not the whole 8 s ({secs:.2f} s)")
check(w.made[0].closed and w.conv.active is None and w.conv.last['outcome'] == 'ended', "mic closed and conversation over")

# ---------------------------------------------------------------- the clip must finish first
w = World([UTT])
w.player.is_busy = True
polls = {'n': 0}


def _sleep(s):
    polls['n'] += 1
    if polls['n'] == 5:
        check(not w.made and 'beep' not in w.player.log, "while the clip is still playing: no beep, mic closed")
        w.player.is_busy = False


w.conv._sleep = _sleep
w.run()
check(polls['n'] >= 5 and w.player.log[0] == 'beep' and len(w.relay.posts) == 1, "beep and mic only after the clip has finished")

# ---------------------------------------------------------------- no speech
w = World([quiet(20)])
w.run()
check(w.player.log == ['beep', 'light_on', 'light_off'] and not w.relay.posts and w.conv.last['outcome'] == 'no speech',
      "no speech within `seconds`: light off, stop, nothing sent")
check(8.0 <= w.made[0].pos / SR <= 8.5, f"mic was open for the 8 s asked for ({w.made[0].pos / SR:.2f} s)")
w = World([quiet(20)])
w.run({'conversation_id': 'c1', 'seconds': 3})
check(3.0 <= w.made[0].pos / SR <= 3.5, "`seconds` from the relay is used")

# ---------------------------------------------------------------- barking / music are not speech
for name, hz in (('barking', 3000), ('music', 5000)):
    w = World([np.concatenate([quiet(1.0), tone(4.0, hz), quiet(6.0)])])
    w.run()
    check(not w.relay.posts and w.conv.last['outcome'] == 'no speech', f"{name} during the wait does not open a turn")
w = World([np.concatenate([quiet(1.0), tone(2.0, 3000), quiet(1.0), speech(1.5), quiet(4.0)])])
w.run()
check(len(w.relay.posts) == 1 and wav_info(w.relay.posts[0]['fields']['file'])[3] < 4.5,
      "speech after barking is picked up, the barking is not in the recording")

# ---------------------------------------------------------------- 30 s cap, noisy room
w = World([np.concatenate([quiet(1.0), speech(50.0)])])
w.run()
secs = wav_info(w.relay.posts[0]['fields']['file'])[3]
check(29.0 <= secs <= 30.01, f"speech that never stops is cut at 30 s ({secs:.2f} s)")
w = World([np.concatenate([quiet(1.0), speech(2.0), tone(20.0, 5000)])])
w.run()
secs = wav_info(w.relay.posts[0]['fields']['file'])[3]
check(secs <= 6.0, f"room that never goes quiet (music): ends about 1.5 s after the last speech ({secs:.2f} s)")

# ---------------------------------------------------------------- reply handling
w = World([UTT])
w.relay.replies = [{'audio_url': None, 'listen_again': False}]
w.run()
check(not any(isinstance(x, tuple) for x in w.player.log), "audio_url null: stays silent")
w = World([UTT, UTT, quiet(30)])
w.dog = None
w.relay.replies = [{'audio_url': 'u1.mp3', 'listen_again': True, 'listen_seconds': 5, 'turns_left': 4},
                   {'audio_url': None, 'listen_again': True, 'listen_seconds': 4, 'turns_left': 3}]
w.run()
check(w.player.log == ['beep', 'light_on', 'light_off', ('play', 'u1.mp3'),
                       'beep', 'light_on', 'light_off',
                       'beep', 'light_on', 'light_off'],
      f"listen_again: beep + light + mic again after each reply ({w.player.log})")
check(len(w.relay.posts) == 2 and all(p['fields']['conversation_id'] == 'c1' for p in w.relay.posts),
      "every turn carries the same conversation_id")
check(all('dog_id' not in p['fields'] for p in w.relay.posts), "no dog selected: dog_id left out")
check(4.0 <= w.made[2].pos / SR <= 4.5 and w.conv.last == {'conversation_id': 'c1', 'outcome': 'no speech', 'turns': 2},
      "third listen used listen_seconds=4 and ended on silence")

# ---------------------------------------------------------------- errors: stop, no retry
for fail, name in ((500, 'HTTP 500'), ('raise', 'no reply within 30 s')):
    w = World([UTT, UTT])
    w.relay.fail = fail
    w.run()
    check(len(w.relay.posts) == 1 and len(w.made) == 1 and not w.light.is_on
          and w.conv.last['outcome'] == 'relay error' and w.player.log.count('beep') == 1,
          f"{name}: light off, stop, no retry")

# ---------------------------------------------------------------- cancel
def cancel_case(name, trigger, expect, while_speaking=False):
    w = World([np.concatenate([quiet(1.0), speech(20.0)]) if while_speaking else quiet(20)])
    w.hook = lambda mic: trigger(w) if mic.pos >= (3 * SR) else None
    w.run()
    check(not w.relay.posts and w.made[0].closed and not w.light.is_on and w.made[0].pos <= 3.5 * SR
          and expect in w.conv.last['outcome'],
          f"{name}: mic closed at once, light off, nothing sent ({w.conv.last['outcome']})")


cancel_case('robot goes to sleep', lambda w: w.state.update(asleep=True), 'asleep')
cancel_case('mode change', lambda w: w.state.update(mode='silent_guardian'), 'mode changed')
cancel_case('connection lost', lambda w: setattr(w.relay, '_connected', False), 'connection lost')
cancel_case('another clip (audio starts)', lambda w: setattr(w.player, 'is_busy', True), 'another clip')
cancel_case('another play_sound', lambda w: w.conv.clip_starting(), 'another clip')
cancel_case('sleep while the owner is speaking', lambda w: w.state.update(asleep=True), 'asleep', while_speaking=True)

w = World([UTT])
w.relay.replies = [{'audio_url': 'u1.mp3', 'listen_again': True, 'listen_seconds': 5}]
orig = w.relay.http_sync


def slow_post(*a, **k):
    out = orig(*a, **k)
    w.state['mode'] = 'coach'          # mode changes while the relay is thinking
    return out


w.relay.http_sync = slow_post
w.run()
check(not any(isinstance(x, tuple) for x in w.player.log) and len(w.made) == 1 and 'mode changed' in w.conv.last['outcome'],
      "mode change while waiting for the reply: reply not played, no further listening")

# a new clip with its own listen_after replaces the running conversation
w = World([quiet(20), UTT])
started = {'done': False}


def restart(mic):
    if mic.pos >= 2 * SR and not started['done']:
        started['done'] = True
        w.conv.clip_starting()
        first = w.conv._thread
        w.conv.begin({'conversation_id': 'c2', 'seconds': 8})
        started['first'] = first


w.hook = restart
w.conv.begin({'conversation_id': 'c1', 'seconds': 8})
started_thread = w.conv._thread
import time as _t  # noqa: E402
for _ in range(200):
    if started.get('done') and w.conv.active is None:
        break
    _t.sleep(0.05)
check(len(w.relay.posts) == 1 and w.relay.posts[0]['fields']['conversation_id'] == 'c2' and w.made[0].closed,
      "a new greeting clip ends the old conversation and starts its own")

# ---------------------------------------------------------------- never saved
src = Path(ac.__file__).read_text()
import re  # noqa: E402
check(not re.search(r'(?<![\w.])open\(', src.replace('def open(', '')) and 'tempfile' not in src and 'Path(' not in src,
      "the module never opens a file: the recording only exists in memory")
check(wav_info(ac.beep_wav())[:3] == (16000, 1, 2) and 0.1 < wav_info(ac.beep_wav())[3] < 0.3, "beep is a short tone")
check(ac.is_speech({'Speech': 0.9}) and not ac.is_speech({'Speech': 0.6, 'Bark': 0.9})
      and not ac.is_speech({'Speech': 0.6, 'Music': 0.8}) and not ac.is_speech({'Speech': 0.3}),
      "speech must lead the bark and music classes")

# ---------------------------------------------------------------- play_sound wiring
import inspect  # noqa: E402
import types  # noqa: E402
import services.cloud.tool_dispatcher as td  # noqa: E402

calls = []
fake_conv = types.SimpleNamespace(begin=lambda la: calls.append(('begin', la)) or True,
                                  clip_starting=lambda: calls.append(('clip_starting',)),
                                  attach_relay=lambda relay: None)
ac._instance = fake_conv
disp = td.ToolDispatcher.__new__(td.ToolDispatcher)
disp._relay = types.SimpleNamespace(_connected=True)
la = {'conversation_id': 'c9', 'seconds': 8, 'turns_left': 5}
check(disp._start_listen_after({'url': 'x', 'listen_after': la}) is True and calls[-1] == ('begin', la),
      "play_sound with listen_after starts the conversation")
calls.clear()
check(disp._start_listen_after({'url': 'x'}) is False and not calls, "play_sound without listen_after starts nothing")
body = inspect.getsource(td.ToolDispatcher._tool_play_sound)
check(body.index('clip_starting()') < body.index('download_sync') and body.count('_start_listen_after(args)') == 2,
      "every play_sound first ends a listening conversation; both clip kinds can carry listen_after")
ac._instance = None

print()
print('FAILED: ' + '; '.join(FAILS) if FAILS else 'ALL PASS')
sys.stdout.flush()
os._exit(1 if FAILS else 0)
