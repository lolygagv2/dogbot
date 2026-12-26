#!/usr/bin/env python3
"""Music truth at both ends (2026-12-26).

 * usb_audio: a track that plays to its end must send audio_state 'stopped'
   once (get_status() and the loop watcher both used to clear the flag
   silently, so the relay's music event stayed open until the next play).
 * Silent Guardian: calming music counts as started only when play_file()
   says so. A failed track is skipped with a WARNING, the next one is tried,
   and when none starts the music-plan volume is put back and the
   intervention's music flag stays False.

Run: /home/morgan/dogbot/env_new/bin/python tests/media/test_music_start_and_natural_end.py
Standalone (no pytest). pygame is stubbed before import: importing usb_audio
for real runs pygame.mixer.init() and would seize the robot's USB audio device.
"""
import logging
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.CRITICAL)


class FakeMusic:
    busy = False

    def get_busy(self):
        return self.busy

    def load(self, path):
        pass

    def play(self, loops=0):
        self.busy = True

    def stop(self):
        self.busy = False


FAKE_MUSIC = FakeMusic()
_fake_pygame = types.ModuleType("pygame")
_fake_pygame.mixer = types.SimpleNamespace(music=FAKE_MUSIC, init=lambda **kw: None,
                                           quit=lambda: None, get_init=lambda: True)
sys.modules["pygame"] = _fake_pygame

from services.media.usb_audio import USBAudioService  # noqa: E402

FAILS = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


def make_audio():
    svc = object.__new__(USBAudioService)
    svc.logger = logging.getLogger("test.usb_audio")
    svc.initialized = True
    svc.base_path = '/nonexistent'
    svc._lock = threading.RLock()
    svc._loading = False
    svc._paused = False
    svc._is_looping = False
    svc._music_playing = False
    svc._playlist, svc._current_index = ['default/bach.mp3'], 0
    svc._playlist_track = 'default/bach.mp3'
    svc._loop_mode = 'off'
    svc._last_play_time = 0.0
    svc.sent = []
    svc._send_audio_event = lambda state, track=None: svc.sent.append((state, track))
    return svc


def test_natural_end_sends_stopped_once():
    a = make_audio()
    a._music_playing, FAKE_MUSIC.busy = True, True
    a._last_play_time = time.time() - 60
    st = a.get_status()
    check(st['audio']['playing'] is True and not a.sent, "still playing: no event")
    FAKE_MUSIC.busy = False                       # the track ran out
    st = a.get_status()
    check(st['audio']['playing'] is False and a.sent == [('stopped', 'default/bach.mp3')],
          f"track ended by itself -> one 'stopped' event ({a.sent})")
    a.get_status()
    a.stop()
    check(len(a.sent) == 1, f"later get_status()/stop() do not send it again ({a.sent})")


def test_no_false_stop_while_a_track_is_starting():
    a = make_audio()
    a._music_playing, FAKE_MUSIC.busy = True, False
    a._last_play_time = time.time()               # play() was just called; not busy yet
    a.get_status()
    check(a._music_playing and not a.sent, "inside the 2 s start-up grace: nothing sent")
    a._last_play_time, a._loading = time.time() - 60, True
    a.get_status()
    check(a._music_playing and not a.sent, "while a file is loading: nothing sent")


def test_stop_by_command_still_sends_one_stopped():
    a = make_audio()
    a._music_playing, FAKE_MUSIC.busy = True, True
    a._last_play_time = time.time() - 60
    a.stop()
    a.get_status()
    check(a.sent == [('stopped', 'default/bach.mp3')], f"stop() -> exactly one 'stopped' ({a.sent})")


# ─── Silent Guardian: did the music really start? ───────────────────────

from modes.silent_guardian import SilentGuardianMode, SGState  # noqa: E402
import services.media.volume_manager as vm_mod                  # noqa: E402


class FakeVolume:
    def __init__(self, level=60):
        self.level, self.sets = level, []

    def get_volume(self):
        return self.level

    def set_volume(self, v, **kw):
        self.level = v
        self.sets.append(v)


class FakeAudio:
    """play_file answers from a script: {basename: result dict}."""
    def __init__(self, results):
        self.results, self.played, self.seen_starting = results, [], []
        self.sg = None

    def play_file(self, path, loop=False):
        self.played.append(os.path.basename(path))
        self.seen_starting.append(self.sg.calming_track_starting)
        return self.results.get(os.path.basename(path), {'success': True})


class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def make_sg(results, plan=None):
    base = tempfile.mkdtemp(prefix='sgmusic_')
    os.makedirs(os.path.join(base, 'songs', 'default'))
    tracks = ['songs/default/a.mp3', 'songs/default/b.mp3']
    for t in tracks:
        Path(base, t).write_bytes(b'x')
    sg = SilentGuardianMode.__new__(SilentGuardianMode)
    sg.config = {'audio_paths': {'calming_music_playlist': tracks, 'base': base}}
    sg.audio = FakeAudio(results)
    sg.audio.sg = sg
    sg.calming_music_playing = False
    sg.calming_last_track = None
    sg.calming_track_started_at = 0.0
    sg.calming_music_index = 0
    sg.fsm_state = SGState.INTERVENTION
    sg.intervention_music_started = False
    sg._music_plan = lambda: plan
    return sg


def test_sg_failed_track_is_skipped_and_the_next_one_plays():
    sg = make_sg({'a.mp3': {'success': False, 'error': 'Audio lock still blocked after recovery'}})
    sg.calming_last_track = 'zzz'                 # so both tracks are candidates
    cap = LogCapture()
    sg_log = logging.getLogger('modes.silent_guardian')
    sg_log.setLevel(logging.DEBUG)
    sg_log.addHandler(cap)
    sg._start_calming_music()
    warned = [r.getMessage() for r in cap.records if r.levelno == logging.WARNING]
    check(sg.calming_music_playing and sg.calming_last_track == 'songs/default/b.mp3'
          and sg.intervention_music_started, f"the track that started is the one recorded ({sg.audio.played})")
    if 'a.mp3' in sg.audio.played:
        check(any('a.mp3' in m and 'Audio lock still blocked' in m for m in warned),
              f"WARNING names the failed track and its error ({warned})")
    check(all(sg.audio.seen_starting) and sg.calming_track_starting is False,
          "calming_track_starting is True only inside play_file()")


def test_sg_no_track_starts_restores_volume_and_says_no_music():
    fail = {'success': False, 'error': 'Audio not initialized'}
    vol = FakeVolume(60)
    real = vm_mod.get_volume_manager
    vm_mod.get_volume_manager = lambda: vol
    try:
        sg = make_sg({'a.mp3': fail, 'b.mp3': fail}, plan={'enabled': True, 'volume': 35})
        sg._start_calming_music()
    finally:
        vm_mod.get_volume_manager = real
    check(sorted(sg.audio.played) == ['a.mp3', 'b.mp3'], f"every track was tried ({sg.audio.played})")
    check(sg.calming_music_playing is False and sg.intervention_music_started is False,
          "no track started -> calming_music_playing False, intervention music flag False")
    check(vol.sets == [35, 60] and vol.level == 60, f"music-plan volume put back ({vol.sets})")


def test_sg_success_keeps_plan_volume_until_stop():
    vol = FakeVolume(60)
    real = vm_mod.get_volume_manager
    vm_mod.get_volume_manager = lambda: vol
    try:
        sg = make_sg({}, plan={'enabled': True, 'volume': 35})
        sg._start_calming_music()
        check(sg.calming_music_playing and vol.level == 35 and sg.intervention_music_started,
              "started: plan volume stays while the music plays")
        sg.audio.stop = lambda: None
        sg._stop_calming_music()
        check(vol.level == 60, "stop puts the owner's volume back")
    finally:
        vm_mod.get_volume_manager = real


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn()
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)
