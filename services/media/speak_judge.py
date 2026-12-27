#!/usr/bin/env python3
"""
services/media/speak_judge.py - judges the "speak" trick on a real bark score (2026-12-27).

Before: the coach counted any BarkGate event (an energy gate) after the cue
and reported confidence 1.0, so noise was rewarded. Now, for the listening
window after the cue, this class captures the microphone (PipeWire, shared
with bark detection), scores every 0.25 s with YAMNet and accepts a window as
a bark only when:

  * Bark / Bow-wow scores at least SPEAK_MIN_BARK_SCORE,
  * it is a bark by the same rule the sound-alert listener uses, and
  * it scores at least as high as Speech / Music / Singing (voices, TV), and
  * the robot's own speaker was silent during the window.

The confidence reported with the attempt is that bark score. A short clip of
each result is saved under <media>/speak_clips (deleted after 7 days).
"""
import logging
import threading
import time
import wave
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger('SpeakJudge')

SAMPLE_RATE = 16000
WINDOW = 15600                  # YAMNet input, 0.975 s
HOP = 4000                      # 0.25 s
SPEAK_MIN_BARK_SCORE = 0.30
KEEP_S = 25.0                   # audio kept in memory while listening
MAX_LISTEN_S = 30.0             # the capture closes itself after this
CLIP_BEFORE_S = 1.0
CLIP_AFTER_S = 1.5
CLIP_FALLBACK_S = 4.0           # no bark: the loudest stretch of this length
CLIP_DAYS = 7
CLIP_SUBFOLDER = 'speak_clips'
OWN_SOUND_TAIL_S = 0.3


def score_window(x: np.ndarray, classifier) -> Dict[str, Any]:
    """One 0.975 s window -> {'bark', 'human', 'is_bark', 'accepted'}."""
    from ai.dog_sound_mapper import BARK, HUMAN_MEDIA, NEEDED, acoustic_features, map_window
    scores = classifier.window_scores(x, NEEDED)
    mapped = map_window(scores, acoustic_features(x))
    bark = max(float(scores.get(n, 0.0)) for n in BARK)
    human = max(float(scores.get(n, 0.0)) for n in HUMAN_MEDIA)
    is_bark = bool(mapped.get('is_bark'))
    return {'bark': bark, 'human': human, 'is_bark': is_bark,
            'accepted': is_bark and bark >= SPEAK_MIN_BARK_SCORE and bark >= human}


class SpeakJudge:
    def __init__(self, classifier=None, mic=None, speaker_busy_fn: Optional[Callable[[], bool]] = None,
                 clip_dir: Optional[Path] = None):
        self._classifier = classifier
        self._mic = mic
        self._speaker_busy_fn = speaker_busy_fn or _speaker_busy
        self._clip_dir = Path(clip_dir) if clip_dir else None
        self._lock = threading.Lock()
        self._audio: deque = deque()            # (wall time of hop end, samples)
        self._windows: List[Dict[str, Any]] = []
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._busy_until = 0.0
        self.available = False
        self.started_at = 0.0

    # ---- lifecycle ------------------------------------------------------

    def start(self) -> bool:
        """Begin listening. False when the mic or the classifier is missing
        (the coach then falls back to the gate and says so)."""
        try:
            if self._classifier is None:
                from ai.yamnet_classifier import get_yamnet
                self._classifier = get_yamnet()
            if self._mic is None:
                from services.media.agent_conversation import ParecMic
                self._mic = ParecMic()
            if not self._mic.open():
                return False
        except Exception as e:
            logger.warning(f"[SPEAK] judge unavailable: {e}")
            return False
        self.available = True
        self._running = True
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True, name='SpeakJudge')
        self._thread.start()
        return True

    def _run(self) -> None:
        while self._running and time.time() - self.started_at < MAX_LISTEN_S:
            try:
                hop = self._mic.read(HOP)
            except Exception:
                hop = None
            if hop is None:
                break
            self.feed(hop, time.time())
        if self._running:                       # nobody called finish(): never hold the mic
            self._running = False
            try:
                self._mic.close()
            except Exception:
                pass

    def feed(self, hop: np.ndarray, now: float) -> Optional[Dict[str, Any]]:
        """One hop of audio ending at `now` (also the test entry point)."""
        busy = False
        try:
            busy = bool(self._speaker_busy_fn())
        except Exception:
            pass
        with self._lock:
            if busy:
                self._busy_until = now + OWN_SOUND_TAIL_S
            self._audio.append((now, np.asarray(hop, dtype=np.float32)))
            while self._audio and now - self._audio[0][0] > KEEP_S:
                self._audio.popleft()
            parts, n = [], 0
            for _t, a in reversed(self._audio):
                parts.append(a)
                n += len(a)
                if n >= WINDOW:
                    break
            own = now - WINDOW / SAMPLE_RATE < self._busy_until
        if n < WINDOW:
            return None
        x = np.concatenate(parts[::-1])[-WINDOW:]
        try:
            w = score_window(x, self._classifier)
        except Exception as e:
            logger.debug(f"[SPEAK] scoring failed: {e}")
            return None
        w['t'] = now
        w['own_sound'] = own
        if own:
            w['accepted'] = False
        with self._lock:
            self._windows.append(w)
        return w

    # ---- verdict --------------------------------------------------------

    def best_bark(self, since: float = 0.0) -> Optional[Dict[str, Any]]:
        """The strongest accepted bark window that began after `since`."""
        with self._lock:
            ok = [w for w in self._windows
                  if w['accepted'] and w['t'] - WINDOW / SAMPLE_RATE >= since]
        return max(ok, key=lambda w: w['bark']) if ok else None

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            ws = list(self._windows)
        return {'windows': len(ws),
                'max_bark': round(max((w['bark'] for w in ws), default=0.0), 3),
                'max_human': round(max((w['human'] for w in ws), default=0.0), 3),
                'own_sound_windows': sum(1 for w in ws if w['own_sound'])}

    def finish(self, result: str, label: str = 'speak') -> Optional[str]:
        """Stop listening and save the clip for this result. -> file path."""
        self._running = False
        try:
            if self._mic is not None:
                self._mic.close()
        except Exception:
            pass
        with self._lock:
            audio = list(self._audio)
        if not audio:
            return None
        best = self.best_bark(self.started_at)
        samples = np.concatenate([a for _t, a in audio])
        t_end = audio[-1][0]
        t0 = t_end - len(samples) / SAMPLE_RATE
        if best is not None:
            a = best['t'] - WINDOW / SAMPLE_RATE - CLIP_BEFORE_S
            b = best['t'] + CLIP_AFTER_S
        else:
            n = int(CLIP_FALLBACK_S * SAMPLE_RATE)
            if len(samples) > n:
                # the loudest stretch: what the gate most likely reacted to
                e = np.convolve(samples ** 2, np.ones(n, dtype=np.float32), mode='valid')[::HOP]
                start = int(np.argmax(e)) * HOP
                a = t0 + start / SAMPLE_RATE
            else:
                a = t0
            b = a + CLIP_FALLBACK_S
        i0 = max(0, int((a - t0) * SAMPLE_RATE))
        i1 = min(len(samples), int((b - t0) * SAMPLE_RATE))
        if i1 - i0 < SAMPLE_RATE // 4:
            return None
        try:
            d = self._dir()
            d.mkdir(parents=True, exist_ok=True)
            score = f"{best['bark']:.2f}" if best else "none"
            path = d / f"{time.strftime('%Y%m%dT%H%M%S')}_{label}_{result}_{score}.wav"
            pcm = (np.clip(samples[i0:i1], -1.0, 1.0) * 32767).astype(np.int16)
            with wave.open(str(path), 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(pcm.tobytes())
            self._prune(d)
            return str(path)
        except Exception as e:
            logger.warning(f"[SPEAK] clip not saved: {e}")
            return None

    def _dir(self) -> Path:
        if self._clip_dir is None:
            from core.data.wimz_store import MEDIA_DIR
            self._clip_dir = Path(MEDIA_DIR) / CLIP_SUBFOLDER
        return self._clip_dir

    @staticmethod
    def _prune(d: Path) -> None:
        cutoff = time.time() - CLIP_DAYS * 86400
        for p in d.glob('*.wav'):
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
            except OSError:
                pass


def _speaker_busy() -> bool:
    """The robot's own speaker is playing (same sources the sound-alert
    listener pauses for)."""
    try:
        from services.perception.sound_alerts import peek_sound_alert_service
        svc = peek_sound_alert_service()
        if svc is not None:
            return bool(svc._default_speaker_busy())
    except Exception:
        pass
    return False
