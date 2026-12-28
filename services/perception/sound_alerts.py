#!/usr/bin/env python3
"""
services/perception/sound_alerts.py - continuous dog-sound listener -> relay `sound_alert`.

Relay brief 2026-12-26. One event per sound heard:
    {"event_id", "type": "sound_alert", "dog_id": <selected dog id or null>, "ts",
     "data": {"label": "whine", "confidence": 0.82, "peak_db": -14.2, "mode": "idle"}}
The relay answers with the normal `take_photo` command.

  * Listens in idle, silent_guardian, coach and mission (not manual, not while
    asleep), independent of the bark detector's start/stop, so it keeps
    working across mode changes.
  * Own capture: `parec` on the PipeWire default source (16 kHz mono).
    PipeWire shares the mic, so bark detection (arecord) and the WebRTC mic
    keep running. It never opens the ALSA hw device; with no PipeWire source
    it stays idle and retries.
  * Paused while WIM-Z itself makes noise: speech / sfx / music (the audio
    service is busy, or anything called BarkDetectorService.suppress_detection),
    push-to-talk playback, and the treat motor. A window that overlaps any of
    those is dropped.
  * Labels: whine, whimper, howl, yelp, growl (ai/dog_sound_mapper.py), or
    loud_noise when only the volume threshold fired. Never bark.
  * Settings key `auto_checks` (per dog, from the relay): sound_alerts,
    sounds (empty = all), min_confidence, min_db (null = DEFAULT_MIN_DB).
    Nothing is captured or sent while sound_alerts is false or unknown.
  * At most one event per label every 30 s, and 10 s between any two events.

peak_db is the loudest 50 ms of the window in dBFS of the signal as captured
(no software gain). bark_episode.peak_db is on the bark detector's own scale
(after its 30x gain, about +29.5 dB) and is NOT comparable.
"""
import logging
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ai import dog_sound_mapper as mapper

logger = logging.getLogger('SoundAlerts')

SAMPLE_RATE = 16000
WINDOW = 15600                    # YAMNet input, 0.975 s
HOP = WINDOW // 2
WINDOW_S = WINDOW / float(SAMPLE_RATE)
LEVEL_FRAME = 800                 # 50 ms

LISTEN_MODES = ('idle', 'silent_guardian', 'coach', 'mission')
ALL_LABELS = mapper.LABELS + ('loud_noise',)

DEFAULT_MIN_CONFIDENCE = 0.5
DEFAULT_MIN_DB = -25.0            # loud_noise; conversational speech near the robot peaks ~ -39
QUIET_FLOOR_DB = -65.0            # below this the window is not classified at all
PER_LABEL_GAP_S = 30.0
ANY_LABEL_GAP_S = 10.0
OWN_NOISE_TAIL_S = 0.3            # extra margin after our own sound ends
MOTOR_TAIL_S = 1.0                # treats rattle out after the motor stops
MOTOR_STUCK_S = 60.0              # a motor flag older than this is ignored
NORMALISE_PEAK = 0.5              # window is scaled to this peak for the classifier
NORMALISE_MAX_GAIN = 30.0
DEAD_SOURCE_S = 20.0              # all-zero samples for this long = dead source
RESTART_BACKOFF_S = (2.0, 5.0, 15.0, 30.0, 60.0)


def peak_dbfs(x: np.ndarray) -> float:
    """Loudest 50 ms (RMS) of the window, dBFS."""
    n = len(x) // LEVEL_FRAME
    if n == 0:
        return -90.0
    fr = np.asarray(x[:n * LEVEL_FRAME], dtype=np.float64).reshape(n, LEVEL_FRAME)
    rms = float(np.sqrt((fr ** 2).mean(axis=1)).max())
    return round(20.0 * np.log10(max(rms, 1e-9)), 1)


def normalise_auto_checks(value: Any) -> Dict[str, Any]:
    """Relay `auto_checks` value -> {enabled, sounds, min_confidence, min_db}."""
    v = value if isinstance(value, dict) else {}
    sounds = v.get('sounds')
    sounds = [str(s).strip().lower() for s in sounds] if isinstance(sounds, (list, tuple)) else []
    try:
        min_conf = float(v['min_confidence'])
    except (KeyError, TypeError, ValueError):
        min_conf = DEFAULT_MIN_CONFIDENCE
    try:
        min_db = float(v['min_db'])
    except (KeyError, TypeError, ValueError):
        min_db = DEFAULT_MIN_DB
    return {'enabled': v.get('sound_alerts') is True, 'sounds': [s for s in sounds if s],
            'min_confidence': min(1.0, max(0.0, min_conf)), 'min_db': min_db}


class SoundAlertService:
    def __init__(self, *, classifier=None, emitter=None,
                 settings_fn: Optional[Callable[[], Any]] = None,
                 mode_fn: Optional[Callable[[], str]] = None,
                 asleep_fn: Optional[Callable[[], bool]] = None,
                 speaker_busy_fn: Optional[Callable[[], bool]] = None,
                 selected_dog_fn: Optional[Callable[[], Optional[str]]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], float] = time.time):
        self._classifier = classifier
        self._emitter = emitter
        self._settings_fn = settings_fn or self._default_settings
        self._mode_fn = mode_fn or self._default_mode
        self._asleep_fn = asleep_fn or self._default_asleep
        self._speaker_busy_fn = speaker_busy_fn or self._default_speaker_busy
        self._selected_dog_fn = selected_dog_fn or self._default_selected_dog
        self._clock = clock
        self._wall = wall_clock

        self._lock = threading.Lock()
        self._holds: Dict[str, float] = {}          # reason -> monotonic end of our own noise
        self._motor_on_at: Optional[float] = None
        self._motor_off_at = 0.0
        self._busy_seen_at = -1e9                   # last hop the speaker was seen busy
        self._last_sent: Dict[str, float] = {}
        self._last_any = -1e9

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._stop_evt = threading.Event()
        self.state = 'stopped'                      # stopped | idle:<why> | listening | no_source
        self.stats = {'windows': 0, 'dropped_own_noise': 0, 'sent': 0, 'rate_limited': 0,
                      'barks_ignored': 0, 'capture_restarts': 0, 'last_event': None}

    # ------------------------------------------------------------- defaults

    @staticmethod
    def _default_settings():
        from services.cloud.remote_settings import get_remote_settings
        from core.state import get_state
        return get_remote_settings().get_auto_checks(get_state().get_current_dog_id())

    @staticmethod
    def _default_mode() -> str:
        from core.state import get_state
        return get_state().get_contract_mode()

    @staticmethod
    def _default_asleep() -> bool:
        try:
            from services.power.sleep_manager import is_asleep
            return bool(is_asleep())
        except Exception:
            return False

    @staticmethod
    def _default_speaker_busy() -> bool:
        try:
            from services.media.usb_audio import get_usb_audio_service
            audio = get_usb_audio_service()
            # a paused stream still reports busy while the speaker is silent
            return bool(audio.is_busy()) and not getattr(audio, '_paused', False)
        except Exception:
            return False

    @staticmethod
    def _default_selected_dog() -> Optional[str]:
        from core.state import get_state
        return get_state().get_current_dog_id() or None

    def _get_classifier(self):
        if self._classifier is None:
            from ai.yamnet_classifier import get_yamnet
            self._classifier = get_yamnet()
        return self._classifier

    def _get_emitter(self):
        if self._emitter is None:
            from services.cloud.event_emitter import get_event_emitter
            self._emitter = get_event_emitter()
        return self._emitter

    # ------------------------------------------------------------- own noise

    def pause(self, seconds: float, reason: str = 'speaker') -> None:
        """WIM-Z is about to make sound for `seconds` (only ever extends)."""
        until = self._clock() + max(0.0, float(seconds))
        with self._lock:
            if until > self._holds.get(reason, 0.0):
                self._holds[reason] = until

    def release(self, reason: str, tail_seconds: float = 0.0) -> None:
        """The sound behind `reason` ended; keep only `tail_seconds` of it."""
        with self._lock:
            if reason in self._holds:
                self._holds[reason] = self._clock() + max(0.0, float(tail_seconds))

    def set_motor(self, active: bool) -> None:
        """Treat motor driver enabled / disabled."""
        now = self._clock()
        with self._lock:
            if active:
                self._motor_on_at = now
            else:
                self._motor_on_at = None
                self._motor_off_at = now + MOTOR_TAIL_S

    def _own_noise_until(self, now: float) -> float:
        """Monotonic time up to which our own noise reaches (may be > now)."""
        if self._speaker_busy_fn():
            self._busy_seen_at = now
        with self._lock:
            until = max([self._busy_seen_at, self._motor_off_at] + list(self._holds.values()))
            if self._motor_on_at is not None and now - self._motor_on_at < MOTOR_STUCK_S:
                until = max(until, now)
        return until

    # ------------------------------------------------------------- decision

    def process_window(self, x: np.ndarray, now: Optional[float] = None,
                       wall_ts: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """One 0.975 s window ending now. Returns the emitted event or None."""
        now = self._clock() if now is None else now
        cfg = normalise_auto_checks(self._settings_fn())
        if not cfg['enabled']:
            return None
        mode = self._mode_fn()
        if mode not in LISTEN_MODES:
            return None
        self.stats['windows'] += 1
        if now - WINDOW_S < self._own_noise_until(now) + OWN_NOISE_TAIL_S:
            self.stats['dropped_own_noise'] += 1
            return None

        x = np.asarray(x, dtype=np.float32)
        peak_db = peak_dbfs(x)
        if peak_db < QUIET_FLOOR_DB:
            return None
        peak = float(np.abs(x).max())
        gain = min(NORMALISE_MAX_GAIN, NORMALISE_PEAK / peak) if peak > 0 else 1.0
        scores = self._get_classifier().window_scores(x * gain, mapper.NEEDED)
        res = mapper.map_window(scores, mapper.acoustic_features(x))

        label, conf = None, 0.0
        if res['is_bark']:
            self.stats['barks_ignored'] += 1
        else:
            pick = mapper.pick_allowed(res['candidates'], cfg['sounds'])
            if pick is not None:
                c = res['candidates'][pick]
                if cfg['sounds'] and ('whine' in cfg['sounds']) != ('whimper' in cfg['sounds']) \
                        and pick in ('whine', 'whimper'):
                    c = max(res['candidates']['whine'], res['candidates']['whimper'])
                if c >= cfg['min_confidence']:
                    label, conf = pick, c
            if label is None and peak_db >= cfg['min_db'] \
                    and (not cfg['sounds'] or 'loud_noise' in cfg['sounds']):
                ev = res['evidence']
                # A loud dog sound that fits none of the labels is most likely
                # a bark the classifier under-scored: bark_episode's job.
                if ev['bark'] < 0.10 and ev['dog'] < 0.30:
                    label, conf = 'loud_noise', 1.0
        if label is None:
            return None

        if now - self._last_sent.get(label, -1e9) < PER_LABEL_GAP_S \
                or now - self._last_any < ANY_LABEL_GAP_S:
            self.stats['rate_limited'] += 1
            return None
        self._last_sent[label] = now
        self._last_any = now

        data = {'label': label, 'confidence': round(float(conf), 2), 'peak_db': peak_db, 'mode': mode}
        selected = None
        try:
            selected = self._selected_dog_fn()
        except Exception as e:
            logger.debug(f"selected dog unavailable: {e}")
        ts = self._wall() if wall_ts is None else wall_ts
        try:
            ev = self._get_emitter().emit(
                'sound_alert', data, dog_id=selected, resolve_dog=False,
                id_method='owner_selected' if selected else 'none', ts=ts, store=False)
        except Exception as e:
            logger.error(f"sound_alert emit failed: {e}")
            return None
        self.stats['sent'] += 1
        self.stats['last_event'] = {**data, 'ts': ts}
        return ev

    # ------------------------------------------------------------- capture

    def _why_not_listening(self) -> Optional[str]:
        try:
            if not normalise_auto_checks(self._settings_fn())['enabled']:
                return 'sound_alerts off'
            if self._asleep_fn():
                return 'asleep'
            mode = self._mode_fn()
            if mode not in LISTEN_MODES:
                return f'mode {mode}'
        except Exception as e:
            return f'state unavailable: {e}'
        return None

    def _open_capture(self) -> bool:
        exe = shutil.which('parec')
        if not exe:
            return False
        try:
            self._proc = subprocess.Popen(
                [exe, '--format=s16le', f'--rate={SAMPLE_RATE}', '--channels=1',
                 '--latency-msec=100', '--client-name=wimz-sound-alerts'],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            return True
        except Exception as e:
            logger.warning(f"sound alert capture failed to start: {e}")
            self._proc = None
            return False

    def _close_capture(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        except Exception:
            pass
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass

    def _read(self, nbytes: int) -> Optional[bytes]:
        """Exactly nbytes from the capture, or None when it ended."""
        buf = bytearray()
        proc = self._proc
        while proc is not None and len(buf) < nbytes and self._running:
            chunk = proc.stdout.read(nbytes - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf) if len(buf) == nbytes else None

    def _run(self) -> None:
        fails = 0
        ring = np.zeros(0, dtype=np.float32)
        zero_since: Optional[float] = None
        last_reason = None
        while self._running:
            reason = self._why_not_listening()
            if reason:
                if self._proc is not None:
                    self._close_capture()
                    ring = np.zeros(0, dtype=np.float32)
                if reason != last_reason:
                    logger.info(f"Sound alerts not listening: {reason}")
                    last_reason = reason
                self.state = f'idle:{reason}'
                self._stop_evt.wait(1.0)
                continue
            if self._proc is None:
                if not self._open_capture():
                    self.state = 'no_source'
                    delay = RESTART_BACKOFF_S[min(fails, len(RESTART_BACKOFF_S) - 1)]
                    if fails == 0:
                        logger.warning("Sound alerts: no PipeWire capture (parec); retrying")
                    fails += 1
                    self._stop_evt.wait(delay)
                    continue
                ring = np.zeros(0, dtype=np.float32)
                zero_since = None
                self.state = 'listening'
                if last_reason != 'listening':
                    logger.info("Sound alerts listening (PipeWire default source, 16 kHz)")
                    last_reason = 'listening'
            raw = self._read(HOP * 2)
            if raw is None:
                if not self._running:
                    break
                self._close_capture()
                self.stats['capture_restarts'] += 1
                delay = RESTART_BACKOFF_S[min(fails, len(RESTART_BACKOFF_S) - 1)]
                fails += 1
                logger.warning(f"Sound alert capture ended; restarting in {delay:.0f}s")
                self._stop_evt.wait(delay)
                continue
            chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            now = self._clock()
            if not chunk.any():
                zero_since = zero_since if zero_since is not None else now
                if now - zero_since > DEAD_SOURCE_S:
                    logger.warning("Sound alert capture is all zeros (dead source); reopening")
                    self._close_capture()
                    self.stats['capture_restarts'] += 1
                    fails += 1
                    self._stop_evt.wait(RESTART_BACKOFF_S[min(fails, len(RESTART_BACKOFF_S) - 1)])
                    continue
            else:
                zero_since = None
                fails = 0
            ring = np.concatenate([ring, chunk])[-WINDOW:]
            if len(ring) < WINDOW:
                continue
            try:
                self.process_window(ring, now=now)
            except Exception as e:
                logger.error(f"sound alert window failed: {e}", exc_info=True)
                self._stop_evt.wait(1.0)
        self._close_capture()
        self.state = 'stopped'

    # ------------------------------------------------------------- lifecycle

    def start(self) -> bool:
        if self._running:
            return True
        self._running = True
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name='SoundAlerts')
        self._thread.start()
        logger.info("Sound alert service started")
        return True

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._stop_evt.set()
        self._close_capture()
        if self._thread:
            self._thread.join(timeout=3.0)
        logger.info("Sound alert service stopped")

    def get_status(self) -> Dict[str, Any]:
        try:
            cfg = normalise_auto_checks(self._settings_fn())
        except Exception:
            cfg = None
        return {'running': self._running, 'state': self.state, 'settings': cfg, **self.stats}


_instance: Optional[SoundAlertService] = None
_instance_lock = threading.Lock()


def get_sound_alert_service() -> SoundAlertService:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = SoundAlertService()
        return _instance


def peek_sound_alert_service() -> Optional[SoundAlertService]:
    return _instance


# Hooks for the code that makes WIM-Z's own noise. They never create the
# service and never raise, so they are safe on the audio and motor paths.

def note_own_sound(seconds: float, reason: str = 'speaker') -> None:
    try:    # history for the bark check's own_noise stamp (changes nothing)
        from core.audio import own_noise
        own_noise.note_speaker(seconds, reason)
    except Exception:
        pass
    svc = _instance
    if svc is not None:
        try:
            svc.pause(seconds, reason)
        except Exception:
            pass


def note_own_sound_ended(reason: str, tail_seconds: float = 0.0) -> None:
    svc = _instance
    if svc is not None:
        try:
            svc.release(reason, tail_seconds)
        except Exception:
            pass


def note_treat_motor(active: bool) -> None:
    try:    # history for the bark check's own_noise stamp (changes nothing)
        from core.audio import own_noise
        own_noise.set_active('dispenser', bool(active))
    except Exception:
        pass
    svc = _instance
    if svc is not None:
        try:
            svc.set_motor(active)
        except Exception:
            pass
