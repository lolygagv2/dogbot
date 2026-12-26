#!/usr/bin/env python3
"""
services/media/agent_conversation.py - listen after a greeting clip and talk back.

Relay brief 2026-12-26. A `play_sound` may carry
    data.listen_after = {"conversation_id": "...", "seconds": 8, "turns_left": 5}
(absent = the microphone is never opened). The play_sound command_result is
sent right away as before; this runs beside it:

  1. when the clip has finished: beep, listening light on, mic open for up to
     `seconds` waiting for speech to start;
  2. no speech: light off, stop, nothing sent;
  3. speech: record until about 1 s of silence (max 30 s, 16 kHz mono WAV, kept
     in memory only - never written to disk) and POST /agent/utterance
     (HMAC; multipart file, conversation_id, dog_id = the selected dog or left out);
  4. reply {audio_url, listen_again, listen_seconds, turns_left}: play
     audio_url unless null; listen_again -> step 1 with listen_seconds and the
     same conversation_id; otherwise light off and stop;
  5. cancelled at once when the robot goes to sleep, changes mode, starts
     another clip, or loses the relay connection;
  6. HTTP error or no reply within 30 s: light off, stop, no retry.

Voice detection is YAMNet's Speech class on the last 0.975 s, every 0.25 s:
a window counts as speech only when Speech leads the bark and music classes,
so barking and music do not open a turn. WIM-Z's own voice is kept out by
opening the mic only after the clip and the beep have ended (and the capture
is PipeWire's echo-cancelled source). The end of speech is 1 s of frames
below the room's noise floor, or - in a room that never gets quiet - 1.5 s
without a speech window.
"""
import io
import logging
import math
import shutil
import struct
import subprocess
import threading
import time
import wave
from typing import Any, Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger('AgentConversation')

SAMPLE_RATE = 16000
WINDOW = 15600                 # YAMNet input (0.975 s)
HOP = 4000                     # 0.25 s between decisions
FRAME = 480                    # 30 ms energy frames
MAX_UTTERANCE_S = 30.0
END_SILENCE_S = 1.0
END_NO_SPEECH_S = 1.5          # fallback when the room never goes quiet
PRE_ROLL_S = 0.3               # kept before the first speech window
MAX_LISTEN_S = 30.0            # ceiling on the relay's `seconds`
REPLY_TIMEOUT_S = 30.0
CLIP_WAIT_MAX_S = 90.0
SPEECH_MIN = 0.5
QUIET_FLOOR = 10 ** (-65 / 20.0)      # a window below this peak is silence
SILENCE_MIN = 10 ** (-55 / 20.0)      # floor for the end-of-speech threshold
NORMALISE_PEAK, NORMALISE_MAX_GAIN = 0.5, 30.0
LISTEN_LIGHT = ('solid', 'white')
BEEP_HZ, BEEP_S = 880.0, 0.15

SPEECH = 'Speech'
NOT_SPEECH = ('Bark', 'Bow-wow', 'Dog', 'Music', 'Singing', 'Howl', 'Whimper (dog)', 'Yip', 'Growling')
VAD_CLASSES = (SPEECH,) + NOT_SPEECH


def beep_wav() -> bytes:
    n = int(SAMPLE_RATE * BEEP_S)
    fade = int(SAMPLE_RATE * 0.01)
    samples = []
    for i in range(n):
        env = min(1.0, i / fade, (n - 1 - i) / fade)
        samples.append(int(9000 * env * math.sin(2 * math.pi * BEEP_HZ * i / SAMPLE_RATE)))
    return pcm_to_wav(struct.pack(f'<{n}h', *samples))


def pcm_to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def is_speech(scores: Dict[str, float]) -> bool:
    """Speech present and stronger than every bark / music class."""
    s = float(scores.get(SPEECH, 0.0))
    return s >= SPEECH_MIN and s >= max(float(scores.get(n, 0.0)) for n in NOT_SPEECH)


class UtteranceDetector:
    """Feed 16 kHz float32 audio in any chunk size. state: waiting -> speech ->
    done. After 'done', samples() is the utterance (pre-roll .. end)."""

    def __init__(self, classifier, wait_s: float):
        self._clf = classifier
        self._wait_n = int(wait_s * SAMPLE_RATE)
        self._buf = np.zeros(0, dtype=np.float32)
        self._decided_at = 0               # samples already covered by a decision
        self.state = 'waiting'             # waiting | speech | done | timeout
        self._start = 0
        self._end = 0
        self._last_speech_n = 0
        self._noise = None

    def _window_is_speech(self, end: int) -> bool:
        seg = self._buf[max(0, end - WINDOW):end]
        peak = float(np.abs(seg).max()) if len(seg) else 0.0
        if peak < QUIET_FLOOR:
            return False
        gain = min(NORMALISE_MAX_GAIN, NORMALISE_PEAK / peak)
        return is_speech(self._clf.window_scores(seg * gain, VAD_CLASSES))

    @staticmethod
    def _frame_rms(x: np.ndarray) -> np.ndarray:
        n = len(x) // FRAME
        if n == 0:
            return np.zeros(0)
        return np.sqrt((x[:n * FRAME].astype(np.float64).reshape(n, FRAME) ** 2).mean(axis=1))

    def feed(self, chunk: np.ndarray) -> str:
        if self.state in ('done', 'timeout'):
            return self.state
        self._buf = np.concatenate([self._buf, np.asarray(chunk, dtype=np.float32)])
        while len(self._buf) - self._decided_at >= HOP and self.state in ('waiting', 'speech'):
            self._decided_at += HOP
            end = self._decided_at
            speech = self._window_is_speech(end)
            if self.state == 'waiting':
                if speech:
                    win_start = max(0, end - WINDOW)
                    rms = self._frame_rms(self._buf[:win_start])
                    self._noise = float(np.percentile(rms, 20)) if len(rms) >= 5 else None
                    self._start = max(0, win_start - int(PRE_ROLL_S * SAMPLE_RATE))
                    self._last_speech_n = end
                    self.state = 'speech'
                elif end >= self._wait_n:
                    self.state = 'timeout'
                continue
            # state == 'speech'
            if speech:
                self._last_speech_n = end
            thr = max(SILENCE_MIN, 2.5 * self._noise) if self._noise else SILENCE_MIN * 2
            tail = self._frame_rms(self._buf[max(self._start, end - int(END_SILENCE_S * SAMPLE_RATE)):end])
            quiet = (len(tail) >= int(END_SILENCE_S * SAMPLE_RATE / FRAME) - 1 and bool((tail < thr).all())
                     and end - self._start >= int((PRE_ROLL_S + END_SILENCE_S) * SAMPLE_RATE))
            no_speech = (end - self._last_speech_n) >= int(END_NO_SPEECH_S * SAMPLE_RATE)
            too_long = (end - self._start) >= int(MAX_UTTERANCE_S * SAMPLE_RATE)
            if quiet or no_speech or too_long:
                self._end = end
                self.state = 'done'
        return self.state

    def samples(self) -> np.ndarray:
        end = min(self._end, self._start + int(MAX_UTTERANCE_S * SAMPLE_RATE))
        return self._buf[self._start:end]


class ParecMic:
    """PipeWire default source (echo-cancelled), 16 kHz mono. Shares the mic
    with bark detection; nothing is written to disk."""

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None

    def open(self) -> bool:
        exe = shutil.which('parec')
        if not exe:
            return False
        self._proc = subprocess.Popen(
            [exe, '--format=s16le', f'--rate={SAMPLE_RATE}', '--channels=1', '--latency-msec=50',
             '--client-name=wimz-conversation'],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        return True

    def read(self, nsamples: int) -> Optional[np.ndarray]:
        proc = self._proc
        if proc is None:
            return None
        buf = bytearray()
        while len(buf) < nsamples * 2:
            chunk = proc.stdout.read(nsamples * 2 - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return np.frombuffer(bytes(buf), dtype=np.int16).astype(np.float32) / 32768.0

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass


class AgentConversation:
    def __init__(self, relay=None, *, classifier=None, mic_factory: Callable[[], Any] = ParecMic,
                 player=None, light=None, state_fn: Optional[Callable[[], Dict[str, Any]]] = None,
                 selected_dog_fn: Optional[Callable[[], Optional[str]]] = None,
                 sleep: Callable[[float], None] = time.sleep):
        self._relay = relay
        self._classifier = classifier
        self._mic_factory = mic_factory
        self._player = player or _Player()
        self._light = light or _Light()
        self._state_fn = state_fn or self._default_state
        self._selected_dog_fn = selected_dog_fn or self._default_selected_dog
        self._sleep = sleep
        self._lock = threading.Lock()
        self._gen = 0
        self._cancel_reason: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._mic = None
        self._own_audio = False            # True while WE are playing (beep / reply)
        self.active: Optional[str] = None  # conversation_id while running
        self.last: Dict[str, Any] = {}

    def attach_relay(self, relay) -> None:
        self._relay = relay

    # ------------------------------------------------------------- defaults

    @staticmethod
    def _default_state() -> Dict[str, Any]:
        from core.state import get_state
        asleep = False
        try:
            from services.power.sleep_manager import is_asleep
            asleep = bool(is_asleep())
        except Exception:
            pass
        return {'mode': get_state().get_contract_mode(), 'asleep': asleep}

    @staticmethod
    def _default_selected_dog() -> Optional[str]:
        from core.state import get_state
        return get_state().get_current_dog_id() or None

    def _get_classifier(self):
        if self._classifier is None:
            from ai.yamnet_classifier import get_yamnet
            self._classifier = get_yamnet()
        return self._classifier

    def _connected(self) -> bool:
        return bool(getattr(self._relay, '_connected', False)) if self._relay is not None else False

    # ------------------------------------------------------------- control

    def begin(self, listen_after: Any) -> bool:
        """Called by play_sound once the clip is queued. Returns at once."""
        if not isinstance(listen_after, dict) or not listen_after.get('conversation_id'):
            return False
        try:
            seconds = float(listen_after.get('seconds') or 8)
        except (TypeError, ValueError):
            seconds = 8.0
        seconds = max(1.0, min(seconds, MAX_LISTEN_S))
        with self._lock:
            self._gen += 1
            gen = self._gen
            self._cancel_reason = None
            self._close_mic()
            self.active = str(listen_after['conversation_id'])
            t = threading.Thread(target=self._run, daemon=True, name='AgentConversation',
                                 args=(gen, self.active, seconds, listen_after.get('turns_left')))
            self._thread = t
        t.start()
        return True

    def cancel(self, reason: str) -> None:
        """Stop the running conversation now (closes the mic, light off)."""
        with self._lock:
            if self.active is None:
                return
            self._gen += 1
            self._cancel_reason = reason
            self._close_mic()
        logger.info(f"[CONV] cancelled: {reason}")

    def clip_starting(self) -> None:
        """Another play_sound arrived."""
        self.cancel('another clip started')

    def _close_mic(self) -> None:
        mic, self._mic = self._mic, None
        if mic is not None:
            try:
                mic.close()
            except Exception:
                pass

    def _why_stop(self, gen: int, start_mode: str, listening: bool) -> Optional[str]:
        if gen != self._gen:
            return self._cancel_reason or 'replaced'
        st = self._state_fn()
        if st.get('asleep'):
            return 'robot asleep'
        if st.get('mode') != start_mode:
            return f"mode changed to {st.get('mode')}"
        if not self._connected():
            return 'relay connection lost'
        if listening and not self._own_audio and self._player.busy():
            return 'another clip started'
        return None

    # ------------------------------------------------------------- the turn loop

    def _run(self, gen: int, conversation_id: str, seconds: float, turns_left) -> None:
        outcome = 'ended'
        turns = 0
        try:
            start_mode = self._state_fn().get('mode')
            # the clip that carried listen_after must finish first
            self._own_audio = True
            self._sleep(0.4)
            t0 = time.monotonic()
            while self._player.busy() and time.monotonic() - t0 < CLIP_WAIT_MAX_S:
                if gen != self._gen:
                    outcome = self._cancel_reason or 'replaced'
                    return
                self._sleep(0.1)
            while True:
                why = self._why_stop(gen, start_mode, listening=False)
                if why:
                    outcome = why
                    return
                wav, why = self._listen(gen, start_mode, seconds)
                if why:
                    outcome = why
                    return
                if wav is None:
                    outcome = 'no speech'
                    return
                turns += 1
                reply = self._post(conversation_id, wav)
                wav = None
                if reply is None:
                    outcome = 'relay error'
                    return
                why = self._why_stop(gen, start_mode, listening=False)
                if why:
                    outcome = why
                    return
                if reply.get('audio_url'):
                    self._own_audio = True
                    if not self._player.play_url(self._relay, reply['audio_url'],
                                                 lambda: gen != self._gen):
                        logger.warning("[CONV] reply clip could not be played")
                if not reply.get('listen_again'):
                    return
                try:
                    seconds = max(1.0, min(float(reply.get('listen_seconds') or seconds), MAX_LISTEN_S))
                except (TypeError, ValueError):
                    pass
        except Exception as e:
            outcome = f'error: {e}'
            logger.error(f"[CONV] {conversation_id} failed: {e}", exc_info=True)
        finally:
            self._own_audio = False
            self._light.off()
            with self._lock:
                if gen == self._gen:
                    self._close_mic()
                    self.active = None
            self.last = {'conversation_id': conversation_id, 'outcome': outcome, 'turns': turns}
            logger.info(f"[CONV] {conversation_id}: {outcome} after {turns} turn(s)")

    def _listen(self, gen: int, start_mode: str, seconds: float):
        """Beep, light on, wait for speech, record it. -> (wav|None, stop_reason|None)."""
        self._own_audio = True
        self._player.beep(lambda: gen != self._gen)
        self._own_audio = False
        why = self._why_stop(gen, start_mode, listening=True)
        if why:
            return None, why
        mic = self._mic_factory()
        with self._lock:
            if gen != self._gen:
                return None, self._cancel_reason or 'replaced'
            self._mic = mic
        det = UtteranceDetector(self._get_classifier(), seconds)
        try:
            if not mic.open():
                return None, 'no microphone'
            self._light.on()
            while det.state in ('waiting', 'speech'):
                chunk = mic.read(HOP)
                why = self._why_stop(gen, start_mode, listening=True)
                if why:
                    return None, why
                if chunk is None:
                    return None, 'microphone closed'
                det.feed(chunk)
        finally:
            self._light.off()
            with self._lock:
                if self._mic is mic:
                    self._mic = None
            mic.close()
        if det.state != 'done':
            return None, None
        pcm = (np.clip(det.samples(), -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
        return pcm_to_wav(pcm), None

    def _post(self, conversation_id: str, wav: bytes) -> Optional[Dict[str, Any]]:
        import aiohttp
        form = aiohttp.FormData()
        form.add_field('file', wav, filename='utterance.wav', content_type='audio/wav')
        form.add_field('conversation_id', conversation_id)
        dog_id = None
        try:
            dog_id = self._selected_dog_fn()
        except Exception:
            pass
        if dog_id:
            form.add_field('dog_id', str(dog_id))
        try:
            status, body = self._relay.http_sync('POST', '/agent/utterance', data=form,
                                                 timeout=REPLY_TIMEOUT_S)
        except Exception as e:
            logger.warning(f"[CONV] /agent/utterance failed: {type(e).__name__} {e}")
            return None
        if not (200 <= status < 300) or not isinstance(body, dict):
            logger.warning(f"[CONV] /agent/utterance -> {status}")
            return None
        logger.info(f"[CONV] {conversation_id}: reply audio={'yes' if body.get('audio_url') else 'none'} "
                    f"listen_again={bool(body.get('listen_again'))} turns_left={body.get('turns_left')}")
        return body


class _Player:
    """Speaker side: the relay-clip queue (push_to_talk) and the audio service."""

    @staticmethod
    def _ptt():
        from services.media.push_to_talk import get_push_to_talk_service
        return get_push_to_talk_service()

    def busy(self) -> bool:
        try:
            ptt = self._ptt()
            if ptt.is_playing() or getattr(ptt, '_play_queue', None):
                return True
            from services.media.usb_audio import get_usb_audio_service
            audio = get_usb_audio_service()
            return bool(audio.is_busy()) and not getattr(audio, '_paused', False)
        except Exception:
            return False

    def _wait(self, cancelled: Callable[[], bool], max_s: float) -> None:
        time.sleep(0.3)
        t0 = time.monotonic()
        while self.busy() and time.monotonic() - t0 < max_s and not cancelled():
            time.sleep(0.05)

    def beep(self, cancelled: Callable[[], bool]) -> None:
        try:
            self._ptt().play_audio(beep_wav(), 'wav')
            self._wait(cancelled, 3.0)
            time.sleep(0.15)               # let the tail leave the room
        except Exception as e:
            logger.debug(f"[CONV] beep failed: {e}")

    def play_url(self, relay, url: str, cancelled: Callable[[], bool]) -> bool:
        data = relay.download_sync(url) if relay is not None else None
        if not data:
            return False
        fmt = (url.rsplit('.', 1)[-1].split('?')[0] or 'mp3').lower()
        if fmt not in ('mp3', 'wav', 'aac', 'm4a', 'opus', 'ogg'):
            fmt = 'mp3'
        res = self._ptt().play_audio(data, fmt)
        if not res.get('success'):
            return False
        self._wait(cancelled, 60.0)
        return True


class _Light:
    """Listening light on the LED strip; puts back what was showing, and only
    if nothing else took the strip in the meantime."""

    def __init__(self):
        self._previous = None

    @staticmethod
    def _led():
        from services.media.led import get_led_service
        return get_led_service()

    def on(self) -> None:
        try:
            led = self._led()
            if (led.current_pattern, led.current_color) != LISTEN_LIGHT:
                self._previous = (led.current_pattern, led.current_color)
            led.set_pattern(LISTEN_LIGHT[0], color=LISTEN_LIGHT[1])
        except Exception as e:
            logger.debug(f"[CONV] listening light on failed: {e}")

    def off(self) -> None:
        previous, self._previous = self._previous, None
        if previous is None:
            return
        try:
            led = self._led()
            if (led.current_pattern, led.current_color) != LISTEN_LIGHT:
                return
            pattern, color = previous
            led.set_pattern(pattern if pattern in led.patterns else 'idle', color=color)
        except Exception as e:
            logger.debug(f"[CONV] listening light off failed: {e}")


_instance: Optional[AgentConversation] = None
_instance_lock = threading.Lock()


def get_agent_conversation(relay=None) -> AgentConversation:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = AgentConversation(relay)
        elif relay is not None:
            _instance.attach_relay(relay)
        return _instance


def peek_agent_conversation() -> Optional[AgentConversation]:
    return _instance
