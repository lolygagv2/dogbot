#!/usr/bin/env python3
"""
core/audio/own_noise.py - what the robot itself was doing that makes noise (2026-12-28).

Only keeps a short history so that each sound the bark detector reports can be
stamped with `own_noise` (core/audio/bark_check.py). It changes nothing: it
never mutes, pauses or drops anything.

Kinds, always written in this order and joined by "+":
  cue        a Coach or Mission cue word or reward sound from the speaker
  voice      any other spoken line from the speaker (also push-to-talk)
  music      any music track
  dispenser  the treat motor
  drive      wheel motors or gimbal servos

How it knows:
  speaker    a 10-times-a-second look at the audio service (playing and not
             paused) and at the file it is playing; push-to-talk and every
             "robot is speaking" note arrive through
             services/perception/sound_alerts.py
  dispenser  the treat motor's existing on / off note (same file)
  drive      the same look at the motor service (moving) and at the gimbal
             angles (changed since the last look)
The look only reads; it never creates a service.
"""
import os
import sys
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional, Tuple

ORDER = ('cue', 'voice', 'music', 'dispenser', 'drive')
KEEP_S = 120.0
POLL_S = 0.1
CUE_WORDS = {'sit', 'laydown', 'down', 'come', 'spin', 'speak', 'stand', 'stay', 'crosses', 'quiet'}
REWARD_SOUNDS = {'good', 'good_dog', 'treat'}

_lock = threading.Lock()
_spans: Deque[Tuple[str, float, float]] = deque()        # (kind, start, end)
_active: Dict[str, float] = {}                           # kind -> since (dispenser)
_poller: Optional[threading.Thread] = None
_last_gimbal: Optional[Tuple[float, float]] = None


def speaker_kind(path: Optional[str]) -> str:
    """cue, voice or music for a file the speaker plays."""
    p = (path or '').replace('\\', '/').lower()
    if '/songs/' in p:
        return 'music'
    stem = os.path.splitext(os.path.basename(p))[0]
    if stem in REWARD_SOUNDS or stem in CUE_WORDS or stem.rsplit('_', 1)[-1] in CUE_WORDS:
        return 'cue'                                     # sit, elsa_come, good_dog ...
    return 'voice'


def note(kind: str, seconds: float, now: Optional[float] = None) -> None:
    """`kind` is making noise from now for `seconds`."""
    if kind not in ORDER:
        return
    now = now if now is not None else time.time()
    end = now + max(0.0, float(seconds))
    with _lock:
        for i in range(len(_spans) - 1, max(-1, len(_spans) - 12), -1):
            k, a, b = _spans[i]
            if k == kind and now <= b + 0.05:            # still the same stretch: extend it
                _spans[i] = (k, a, max(b, end))
                break
        else:
            _spans.append((kind, now, end))
        while _spans and _spans[0][2] < now - KEEP_S:
            _spans.popleft()


def set_active(kind: str, active: bool, now: Optional[float] = None) -> None:
    """A noise with an on and an off (the treat motor)."""
    now = now if now is not None else time.time()
    with _lock:
        since = _active.pop(kind, None)
        if active:
            _active[kind] = now
            return
    if since is not None:
        note(kind, max(0.0, now - since) + 1.0, now=since)   # treats rattle out for a second


def note_speaker(seconds: float, reason: str = 'speaker') -> None:
    """From services/perception/sound_alerts.py: the robot is speaking."""
    if reason == 'ptt':
        note('voice', seconds)
        return
    note(speaker_kind(_speaker_path()), seconds)


def during(t0: float, t1: float) -> str:
    """own_noise for the stretch t0..t1: "none" or kinds joined by "+"."""
    with _lock:
        kinds = {k for k, a, b in _spans if a <= t1 and b >= t0}
        kinds |= {k for k, since in _active.items() if since <= t1 and t1 - since < 60.0}
    return '+'.join(k for k in ORDER if k in kinds) or 'none'


# ---- the look -----------------------------------------------------------

def _peek(module: str, name: str):
    m = sys.modules.get(module)
    return getattr(m, name, None) if m is not None else None


def _speaker_path() -> Optional[str]:
    a = _peek('services.media.usb_audio', '_usb_audio_service')
    if a is None:
        return None
    return getattr(a, '_current_path', None) or (
        '/songs/x' if getattr(a, '_music_playing', False) else getattr(a, '_current_track', None))


def poll_once(now: Optional[float] = None) -> None:
    global _last_gimbal
    now = now if now is not None else time.time()
    try:
        a = _peek('services.media.usb_audio', '_usb_audio_service')
        if a is not None and a.is_busy() and not getattr(a, '_paused', False):
            note(speaker_kind(_speaker_path()), POLL_S * 2.5, now)
    except Exception:
        pass
    try:
        m = _peek('services.motion.motor', '_motor_service')
        if m is not None and getattr(m, 'is_moving', False):
            note('drive', POLL_S * 2.5, now)
    except Exception:
        pass
    try:
        p = _peek('services.motion.pan_tilt', '_pantilt_instance')
        if p is not None:
            pos = (float(p.current_pan), float(p.current_tilt))
            if _last_gimbal is not None and pos != _last_gimbal:
                note('drive', 0.5, now)
            _last_gimbal = pos
    except Exception:
        pass


def start() -> None:
    """Start the look (once). Called when bark detection starts."""
    global _poller
    if _poller is not None and _poller.is_alive():
        return

    def loop():
        while True:
            poll_once()
            time.sleep(POLL_S)
    _poller = threading.Thread(target=loop, daemon=True, name='OwnNoise')
    _poller.start()


def reset() -> None:
    """Tests."""
    global _last_gimbal
    with _lock:
        _spans.clear()
        _active.clear()
    _last_gimbal = None
