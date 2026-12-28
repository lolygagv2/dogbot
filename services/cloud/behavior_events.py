"""BehaviorEventService — derives the CONTRACT v2 event stream from the bus.

CONTRACT v2 FINAL (2026-11-06). Subscribes to the internal bus (audio /
system / reward / vision) and turns the robot's existing signals into the
structured event rows, emitted through RelayEventEmitter (-> outbox ->
POST /events). It only LISTENS; it never changes perception or Silent
Guardian (SG) behaviour.

Event `data` per contract:
  bark_episode  {start, end, bark_count, peak_db, severity: low|med|high}
                severity: low <3 barks, med 3-9, high >=10 barks or >60 s
                + from the real-bark check (relay brief 2026-12-28), when it
                ran: bark_score (median of the sounds' bark_score_max),
                bark_score_max, top_other_label, top_other_score, mode,
                barks_confirmed, barks_own_noise. bark_count is unchanged.
  intervention  {time, sg_level, kind: sound|voice|treat|music|approach,
                 episode_id, result: quiet|no_quiet}
  settle        {time, seconds_since_last_intervention, calm_seconds}
  pacing        {start, end, reversals}   (best-effort heuristic, kill switch)
  treat         {time, source: auto|app|connector|agent|schedule, command_id,
                 image_url}  — still captured ~2 s after the dispense (HUD off)
  music         {start, end, track_class}
  mission_run   {mission_id, start, end, result: success|fail|aborted}
  status        {battery, mode, treats_remaining, docked,
                 light_level: mean camera frame brightness 0-255}
  departure /   retired 2026-11-18: never sent.
  arrival
  mode_change   {mode, previous_mode, session_dog_id, source, reason, command_id,
                previous_duration_s} (ROBOT-STATE v2 E1, dog_id null) on every
                switch; mode = the mode just entered; no dog_id (home-wide)
  trick_attempt {time, cue, result: success|no_dog|wrong_pose|timeout,
                 confidence, source: coach|mission|run_trick, attempt}
                 — one per cue given (2026-11-08)
                 + session_id (the coach_session event_id) on Coach cues
  coach_session {cues, successes, tricks, end_reason, treats, end, duration_s}
                 — one per Coach session, for the session dog; ts = session
                 start, event_id made at session start (relay brief 2026-11-20)
"""
import json
import logging
import os
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

from core.bus import get_bus, publish_system_event

_VOICE_BASE = '/home/morgan/dogbot/VOICEMP3'

logger = logging.getLogger('BehaviorEvents')

CONFIG: Dict[str, Any] = {
    'bark_gap_s': 30.0,
    'bark_episode_min_s': 0.0,          # sg_sensitivity.min_episode_s
    'settle_calm_s': 300.0,
    'intervention_outcome_timeout_s': 900.0,
    'pacing_enabled': True,
    'pacing_window_s': 60.0,
    'pacing_min_reversals': 6,
    'pacing_min_travel_frames': 3.0,
    'pacing_reversal_min_dx': 0.10,     # fraction of frame width
    'pacing_end_quiet_s': 20.0,
    'status_period_s': 60.0,
    'status_battery_delta': 5,
    'tick_s': 1.0,
    # The open Coach session is kept on disk so a crash / power loss still
    # yields its coach_session row (same event_id) at the next start.
    'coach_open_file': None,            # None = <data root>/coach_session_open.json
    'coach_open_save_s': 15.0,
    # Stills: capture (HUD off) + upload via the relay media store, attached
    # as data.image_url. Treat: ~2 s after the dispense. bark_episode: on
    # close when severity is high.
    'treat_still_delay_s': 2.0,
    'stills_enabled': True,
}

# dispense_treat(reason=...) -> treat.data.source
_SOURCE_MAP = {
    'manual': 'app', 'app': 'app', 'cloud_command': 'app', 'websocket_command': 'app',
    'xbox': 'app', 'test': 'app', 'manual_pilot': 'app', 'owner': 'app',
    'agent': 'agent', 'connector_trick': 'agent',
    'connector': 'connector', 'ifttt': 'connector', 'webhook': 'connector',
    'schedule': 'schedule', 'mission': 'schedule',
}


def treat_source(reason: Optional[str]) -> str:
    r = (reason or '').lower()
    if r in _SOURCE_MAP:
        return _SOURCE_MAP[r]
    for prefix, src in (('connector', 'connector'), ('agent', 'agent'), ('schedule', 'schedule')):
        if r.startswith(prefix):
            return src
    return 'auto'


def bark_severity(bark_count: int, duration_s: float) -> str:
    if bark_count >= 10 or duration_s > 60:
        return 'high'
    if bark_count >= 3:
        return 'med'
    return 'low'


def _iso(ts: float) -> str:
    from services.cloud.event_emitter import iso_z
    return iso_z(ts)


TRICK_RESULTS = ('success', 'no_dog', 'wrong_pose', 'timeout')
TRICK_SOURCES = ('coach', 'mission', 'run_trick')


def publish_trick_attempt(source: str, cue: str, result: str, confidence: Optional[float] = None,
                          dog_id: Optional[str] = None, dog_name: Optional[str] = None,
                          attempt: Optional[int] = None, behavior: Optional[str] = None,
                          now: Optional[float] = None, id_method: Optional[str] = None) -> None:
    """Producers (coaching engine, mission engine, trick runner) call this once
    per cue given; BehaviorEventService turns it into the relay `trick_attempt`
    row and counts it into the open `coach_session`. Never raises."""
    try:
        if result not in TRICK_RESULTS:
            result = 'timeout'
        publish_system_event('trick_attempt', {
            'source': source, 'cue': cue, 'result': result,
            'confidence': None if confidence is None else round(float(confidence), 3),
            'dog_id': dog_id, 'dog_name': dog_name, 'id_method': id_method,
            'attempt': attempt, 'behavior': behavior,
            'time': float(now or time.time()),
        }, source)
    except Exception as e:
        logger.debug(f"publish_trick_attempt failed: {e}")


class BehaviorEventService:
    def __init__(self, emitter=None, config: Optional[Dict[str, Any]] = None):
        self.config = dict(CONFIG)
        if config:
            self.config.update(config)
        self._emitter = emitter
        self._lock = threading.RLock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.bus = get_bus()

        # bark episode (id pre-generated so interventions can reference it)
        self._ep_id: Optional[str] = None
        self._ep_start: Optional[float] = None
        self._ep_last: float = 0.0
        self._ep_peak: float = -120.0
        self._ep_barks: int = 0
        self._ep_dogs: Dict[str, int] = {}
        self._ep_dog_names: Dict[str, Optional[str]] = {}
        self._last_episode_id: Optional[str] = None
        self._last_gated_bark: float = 0.0

        # intervention / settle
        self._iv_open: Optional[Dict[str, Any]] = None
        self._iv_last_outcome_time: Optional[float] = None
        self._settle_emitted = True
        self._settle_dog: Optional[str] = None

        # pacing: dog_id -> deque[(t, cx)]
        self._pace_hist: Dict[str, Deque[Tuple[float, float]]] = {}
        self._pace_open: Dict[str, Dict[str, Any]] = {}
        self._pace_last_seen: Dict[str, float] = {}
        self._frame_w: float = 1280.0

        # music
        self._music_start: Optional[float] = None
        self._music_track: Optional[str] = None
        self._music_class: str = 'other'
        self._music_trigger: str = 'manual'
        self._music_wire_track: Optional[str] = None
        self._music_plan_owned: bool = False
        self._music_owner_hint_until: float = 0.0

        # missions
        self._mission_start: Dict[Any, Tuple[float, Optional[str]]] = {}

        # coach session (one per Coach activation: coaching_started -> coaching_stopped)
        self._coach: Optional[Dict[str, Any]] = None

        # status
        self._last_status_t: float = 0.0
        self._last_status: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------- lifecycle

    @property
    def emitter(self):
        if self._emitter is None:
            from services.cloud.event_emitter import get_event_emitter
            self._emitter = get_event_emitter()
        return self._emitter

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
        self.bus.subscribe('audio', self._on_audio)
        self.bus.subscribe('system', self._on_system)
        self.bus.subscribe('reward', self._on_reward)
        self.bus.subscribe('vision', self._on_vision)
        self._open_mode_segment()
        try:
            self._recover_coach_session()
        except Exception as e:
            logger.error(f"[BEHAVIOR-EVENTS] coach_session recovery failed: {e}")
        try:
            from services.cloud.music_triggers import get_music_triggers
            get_music_triggers().start()
        except Exception as e:
            logger.error(f"[BEHAVIOR-EVENTS] music triggers not started: {e}")
        self._thread = threading.Thread(target=self._loop, daemon=True, name='BehaviorEvents')
        self._thread.start()
        logger.info("[BEHAVIOR-EVENTS] started")

    def stop(self) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
        for cat, cb in (('audio', self._on_audio), ('system', self._on_system),
                        ('reward', self._on_reward), ('vision', self._on_vision)):
            try:
                self.bus.unsubscribe(cat, cb)
            except Exception:
                pass
        try:
            from services.cloud.music_triggers import get_music_triggers
            get_music_triggers().stop()
        except Exception:
            pass
        now = time.time()
        self._close_mode_segment(now, next_mode='shutdown', reason='service_stop')
        try:
            self.on_coach_stopped(now, end_reason='shutdown')
        except Exception as e:
            logger.debug(f"coach_session close-on-stop failed: {e}")
        try:
            self._close_bark_episode(now)
            for dog_id in list(self._pace_open):
                self._close_pacing(dog_id, now)
            if self._music_start is not None:
                self._close_music(now)
        except Exception as e:
            logger.debug(f"close-on-stop failed: {e}")
        logger.info("[BEHAVIOR-EVENTS] stopped")

    def _loop(self) -> None:
        while self._running:
            try:
                self.tick(time.time())
            except Exception as e:
                logger.error(f"[BEHAVIOR-EVENTS] tick error: {e}")
            time.sleep(self.config['tick_s'])

    def tick(self, now: float) -> None:
        """Time-driven closes (public so tests can drive a fake clock)."""
        with self._lock:
            if self._ep_start is not None and now - self._ep_last >= self.config['bark_gap_s']:
                self._close_bark_episode(now)
            if (self._iv_open is not None
                    and now - self._iv_open['time'] >= self.config['intervention_outcome_timeout_s']):
                self._emit_intervention(now, quiet=False, treat_given=False, music_played=False)
            if (not self._settle_emitted and self._iv_last_outcome_time is not None
                    and now - max(self._iv_last_outcome_time, self._last_gated_bark)
                    >= self.config['settle_calm_s']):
                self._settle_emitted = True
                self.emitter.emit('settle', {
                    'time': _iso(now),
                    'seconds_since_last_intervention': int(now - self._iv_last_outcome_time),
                    'calm_seconds': int(self.config['settle_calm_s']),
                }, dog_id=self._settle_dog)
            for dog_id in list(self._pace_open):
                if now - self._pace_last_seen.get(dog_id, 0) >= self.config['pacing_end_quiet_s']:
                    self._close_pacing(dog_id, now)
            if now - self._last_status_t >= self.config['status_period_s']:
                self._emit_status(now, force=True)
            c = self._coach
            if c is not None and now - c.get('saved_at', 0.0) >= self.config['coach_open_save_s']:
                self._save_coach_open(c, now)

    # ------------------------------------------------------------- bus: audio

    def _sg_loudness_gate(self) -> float:
        try:
            from modes.silent_guardian import get_silent_guardian_mode
            return float(get_silent_guardian_mode().config.get('bark_detection', {})
                         .get('loudness_threshold_db', -28))
        except Exception:
            return -28.0

    def _on_audio(self, event) -> None:
        try:
            if event.subtype == 'bark_detected':
                self.on_bark(event.data or {}, getattr(event, 'timestamp', None) or time.time())
            elif event.subtype == 'audio_state':
                self.on_audio_state(event.data or {}, getattr(event, 'timestamp', None) or time.time())
        except Exception as e:
            logger.error(f"[BEHAVIOR-EVENTS] audio handler: {e}")

    def on_bark(self, data: Dict[str, Any], now: float) -> None:
        loud = data.get('loudness_db')
        try:
            loud = float(loud) if loud is not None else -120.0
        except (TypeError, ValueError):
            loud = -120.0
        if loud < self._sg_loudness_gate():
            return
        with self._lock:
            self._last_gated_bark = now
            if self._ep_start is None:
                from core.data.ids import uuid7
                self._ep_id = uuid7()
                self._ep_start, self._ep_peak, self._ep_barks = now, loud, 0
                self._ep_dogs, self._ep_dog_names = {}, {}
                self._ep_checks, self._ep_mode = [], self._robot_mode()
            self._ep_last = now
            self._ep_peak = max(self._ep_peak, loud)
            self._ep_barks += 1
            if isinstance(data.get('bark_check'), dict):     # real-bark check record of this sound
                self._ep_checks.append(data['bark_check'])
            d = data.get('dog_id')
            if d:
                self._ep_dogs[d] = self._ep_dogs.get(d, 0) + 1
                self._ep_dog_names[d] = data.get('dog_name')
            ep_id, sev = self._ep_id, bark_severity(self._ep_barks, now - self._ep_start)
        # music_plan.on_bark_episode fires as soon as the running episode is
        # severe enough; it never waits for the episode to close.
        try:
            from services.cloud.music_triggers import get_music_triggers
            get_music_triggers().on_bark_progress(ep_id, sev)
        except Exception as e:
            logger.debug(f"[BEHAVIOR-EVENTS] music trigger hook: {e}")

    @staticmethod
    def _robot_mode() -> Optional[str]:
        try:
            from core.state import get_state
            return get_state().get_mode().value
        except Exception:
            return None

    @staticmethod
    def check_fields(checks, mode: Optional[str]) -> Dict[str, Any]:
        """bark_episode data from the real-bark check (relay brief 2026-12-28).
        bark_count is NOT touched: while the check is on practice it keeps
        today's meaning. Nothing is added when no sound was checked."""
        if not checks:
            return {}
        mx = sorted(float(c.get('bark_score_max') or 0.0) for c in checks)
        n = len(mx)
        median = mx[n // 2] if n % 2 else (mx[n // 2 - 1] + mx[n // 2]) / 2.0
        top = max(checks, key=lambda c: float(c.get('top_other_score') or 0.0))
        return {'bark_score': round(median, 3), 'bark_score_max': round(mx[-1], 3),
                'top_other_label': top.get('top_other_label'), 'top_other_score': top.get('top_other_score'),
                'mode': mode or checks[0].get('mode'),
                'barks_confirmed': sum(1 for c in checks if c.get('is_bark')),
                'barks_own_noise': sum(1 for c in checks if (c.get('own_noise') or 'none') != 'none')}

    def current_episode_id(self) -> Optional[str]:
        return self._ep_id if self._ep_start is not None else self._last_episode_id

    def _close_bark_episode(self, now: float) -> None:
        if self._ep_start is None:
            return
        duration = max(0.0, self._ep_last - self._ep_start)
        dog_id = max(self._ep_dogs, key=self._ep_dogs.get) if self._ep_dogs else None
        ep_id = self._ep_id
        data = {'start': _iso(self._ep_start), 'end': _iso(self._ep_last),
                'bark_count': self._ep_barks, 'peak_db': round(self._ep_peak, 1),
                'severity': bark_severity(self._ep_barks, duration),
                'duration_s': round(duration, 1)}
        data.update(self.check_fields(getattr(self, '_ep_checks', []), getattr(self, '_ep_mode', None)))
        self._ep_start = None
        self._last_episode_id = ep_id
        if duration < self.config.get('bark_episode_min_s', 0) and self._ep_barks < 3:
            logger.debug(f"[BEHAVIOR-EVENTS] bark episode below min_episode_s; not emitted")
            return
        kw = dict(dog_id=dog_id, dog_name=self._ep_dog_names.get(dog_id) if dog_id else None,
                  event_id=ep_id)
        if data['severity'] == 'high':
            self._emit_with_still('bark_episode', data, 0.0, **kw)
        else:
            self.emitter.emit('bark_episode', data, **kw)

    def on_audio_state(self, data: Dict[str, Any], now: float) -> None:
        playing = bool(data.get('playing')) or data.get('state') == 'playing'
        track = data.get('track')
        with self._lock:
            if playing and self._music_start is None:
                self._open_music(track, now)
            elif playing and self._music_start is not None and track and track != self._music_track:
                self._close_music(now)
                self._open_music(track, now)
            elif not playing and self._music_start is not None:
                self._close_music(now)

    def _open_music(self, track: Optional[str], now: float) -> None:
        """Playback opened: relay row music {action: "start", track, trigger}."""
        self._music_start, self._music_track = now, track
        self._music_class = self._classify_track(track, now)
        self._music_trigger = self._music_trigger_now()
        self._music_wire_track = self._wire_track(track)
        # A music_plan trigger owns this playback and sends its own start/stop
        # rows; a second pair would double the day's music time. Decided once,
        # here, so the start and the stop row are always skipped together.
        self._music_plan_owned = self._music_plan_session_active()
        if self._music_plan_owned:
            return
        self.emitter.emit('music', {'action': 'start', 'track': self._music_wire_track,
                                    'trigger': self._music_trigger,
                                    'track_class': self._music_class})

    @staticmethod
    def _music_plan_session_active() -> bool:
        try:
            from services.cloud.music_triggers import get_music_triggers
            return bool(get_music_triggers().session_active())
        except Exception:
            return False

    @staticmethod
    def _music_trigger_now() -> str:
        """silent_guardian while Silent Guardian's calming music is playing (or
        its track is being started right now), otherwise manual."""
        try:
            from modes.silent_guardian import get_silent_guardian_mode
            sg = get_silent_guardian_mode()
            if getattr(sg, 'calming_music_playing', False) or getattr(sg, 'calming_track_starting', False):
                return 'silent_guardian'
        except Exception:
            pass
        return 'manual'

    @staticmethod
    def _wire_track(track: Optional[str]) -> Optional[str]:
        """The relay asks for a song sound_id: the registry id when the file
        maps to one, otherwise the file name without its folder."""
        if not track:
            return track
        track = str(track)
        try:
            from services.media.sound_registry import get_sound_registry
            reg = get_sound_registry()
            rel = track.lstrip('/')
            for cand in (track, os.path.join(_VOICE_BASE, 'songs', rel), os.path.join(_VOICE_BASE, rel)):
                if os.path.isabs(cand):
                    sid = reg.id_for_path(cand)
                    if sid:
                        return sid
        except Exception:
            pass
        return os.path.basename(track) or track

    def note_owner_play(self) -> None:
        """Called by app/WS play commands so the next music start is 'owner'."""
        with self._lock:
            self._music_owner_hint_until = time.time() + 5.0

    def _classify_track(self, track: Optional[str], now: float) -> str:
        try:
            from modes.silent_guardian import get_silent_guardian_mode
            sg = get_silent_guardian_mode()
            if getattr(sg, 'calming_music_playing', False) or getattr(sg, 'calming_track_starting', False):
                return 'calming'
            playlist, _ = sg._get_calming_playlist()
            if track and any(str(track).endswith(str(t).split('/')[-1]) for t in playlist):
                return 'calming'
        except Exception:
            pass
        if now <= self._music_owner_hint_until:
            return 'owner'
        return 'other'

    def _close_music(self, now: float) -> None:
        """Playback closed: relay row music {action: "stop", ..., duration_s}."""
        if self._music_start is None:
            return
        start, self._music_start = self._music_start, None
        if self._music_plan_owned:
            return
        self.emitter.emit('music', {'action': 'stop', 'track': self._music_wire_track,
                                    'trigger': self._music_trigger,
                                    'duration_s': round(max(0.0, now - start), 1),
                                    'track_class': self._music_class})

    # ------------------------------------------------------------- bus: system

    def _on_system(self, event) -> None:
        try:
            st, d, now = event.subtype, event.data or {}, getattr(event, 'timestamp', None) or time.time()
            if st == 'sg_escalation':
                self.on_sg_escalation(d, now)
            elif st == 'sg_intervention_record':
                self.on_sg_intervention_record(d, now)
            elif st == 'mission.started':
                with self._lock:
                    self._mission_start[d.get('mission_id')] = (now, d.get('dog_id'))
            elif st in ('mission.completed', 'mission.stopped'):
                self.on_mission_end(st, d, now)
            elif st == 'trick_attempt':
                self.on_trick_attempt(d, now)
            elif st == 'coaching_started':
                self.on_coach_started(now)
            elif st == 'coaching_stopped':
                self.on_coach_stopped(now)
        except Exception as e:
            logger.error(f"[BEHAVIOR-EVENTS] system handler: {e}")

    # ------------------------------------------------------------- coach / cues
    # `trick_attempt` {cue, result: success|no_dog|wrong_pose|timeout,
    # confidence} on EVERY cue given — Coach mode, a mission stage, or the
    # agent's run_trick (data.source says which).
    #
    # `coach_session` (relay brief 2026-11-20): one per Coach session
    # (coaching_started -> coaching_stopped), for ONE dog = session_dog_id:
    #   event_id  made at session START, kept across retries / a reboot
    #   dog_id    the session dog          ts  session start
    #   duration_s (top level on the wire, lifted from data by the outbox pump)
    #   data {cues, successes, tricks, end_reason, treats, end}
    # Every Coach cue of the session carries data.session_id = that event_id.
    # However Coach stops (mode change, sleep, mission, service stop, crash)
    # exactly one row is sent; the relay sums these durations into the day's
    # coach time, so short and empty sessions are sent too. The session dog
    # is fixed on entering Coach (R3), so "another dog" always arrives as a
    # stop followed by a start, i.e. two rows.
    # run_trick enters COACH for its own cue with the engine held; that
    # activation gives no coach cues and is not a coach session (no row).

    def read_session_dog(self) -> Optional[str]:
        try:
            from core.state import get_state
            return get_state().get_session_dog_id()
        except Exception:
            return None

    def read_coach_end_reason(self) -> str:
        """Why Coach just stopped: sleep | mission | timeout | app | connector
        | agent | schedule | relay | admin | robot."""
        try:
            from services.power.sleep_manager import get_sleep_manager
            if get_sleep_manager().is_asleep_target():
                return 'sleep'
        except Exception:
            pass
        try:
            from core.state import get_state
            lm = get_state().get_last_mode_change() or {}
        except Exception:
            lm = {}
        if lm.get('contract_previous_mode') != 'coach':
            return 'robot'
        text = f"{lm.get('contract_reason') or ''} {lm.get('reason') or ''}".lower()
        if 'sleep' in text:
            return 'sleep'
        if lm.get('mode') == 'mission':
            return 'mission'
        if 'timeout' in text:
            return 'timeout'
        return str(lm.get('source') or 'robot')

    def _coach_open_path(self) -> str:
        p = self.config.get('coach_open_file')
        if p:
            return p
        root = os.environ.get('WIMZ_DATA_ROOT') or '/home/morgan/dogbot/data'
        return os.path.join(root, 'coach_session_open.json')

    def _save_coach_open(self, c: Dict[str, Any], now: float) -> None:
        c['saved_at'] = now
        try:
            path = self._coach_open_path()
            tmp = path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump({**c, 'alive_at': now}, f)
            os.replace(tmp, path)
        except Exception as e:
            logger.debug(f"[BEHAVIOR-EVENTS] coach session save failed: {e}")

    def _clear_coach_open(self) -> None:
        try:
            os.remove(self._coach_open_path())
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.debug(f"[BEHAVIOR-EVENTS] coach session file not removed: {e}")

    def _recover_coach_session(self) -> None:
        """Service start: a session file left behind means the last run died
        with Coach open. Send that session now (same event_id), ending at the
        last time it was known to be running."""
        path = self._coach_open_path()
        try:
            with open(path, 'r') as f:
                c = json.load(f)
        except FileNotFoundError:
            return
        except Exception as e:
            logger.warning(f"[BEHAVIOR-EVENTS] unreadable coach session file dropped: {e}")
            self._clear_coach_open()
            return
        if not isinstance(c, dict) or not c.get('event_id') or c.get('start') is None:
            self._clear_coach_open()
            return
        for k, v in (('cues', 0), ('successes', 0), ('treats', 0), ('other_cues', 0), ('tricks', [])):
            c.setdefault(k, v)
        end = float(c.get('alive_at') or c['start'])
        logger.info(f"[BEHAVIOR-EVENTS] recovering coach session {c['event_id']} left open by the last run")
        self._emit_coach_session(c, end, 'reboot')
        self._clear_coach_open()

    def on_trick_attempt(self, d: Dict[str, Any], now: float) -> None:
        result = d.get('result') if d.get('result') in TRICK_RESULTS else 'timeout'
        source = d.get('source') or 'coach'
        row = {
            'time': _iso(float(d.get('time') or now)),
            'cue': d.get('cue'),
            'result': result,
            'confidence': d.get('confidence'),
            'source': source,
        }
        if d.get('attempt') is not None:
            row['attempt'] = d.get('attempt')
        if d.get('behavior'):
            row['behavior'] = d.get('behavior')
        with self._lock:
            c = self._coach
            if c is not None:
                if source == 'coach':
                    c['cues'] += 1
                    if result == 'success':
                        c['successes'] += 1
                    if d.get('cue') and d.get('cue') not in c['tricks']:
                        c['tricks'].append(d.get('cue'))
                    row['session_id'] = c['event_id']
                    self._save_coach_open(c, now)
                else:
                    c['other_cues'] += 1
        self.emitter.emit('trick_attempt', row, dog_id=d.get('dog_id'), dog_name=d.get('dog_name'),
                          id_method=d.get('id_method'))

    def on_coach_started(self, now: float) -> None:
        from core.data.ids import uuid7
        new = {'event_id': uuid7(), 'start': now, 'dog_id': self.read_session_dog(),
               'cues': 0, 'successes': 0, 'treats': 0, 'other_cues': 0, 'tricks': []}
        with self._lock:
            prev = self._coach
            self._coach = new
            self._save_coach_open(new, now)
        if prev is not None:
            self._emit_coach_session(prev, now, 'robot')

    def on_coach_stopped(self, now: float, end_reason: Optional[str] = None) -> None:
        with self._lock:
            c = self._coach
            self._coach = None
        if c is not None:
            try:
                self._emit_coach_session(c, now, end_reason or self.read_coach_end_reason())
            finally:
                self._clear_coach_open()

    def _emit_coach_session(self, c: Dict[str, Any], end: float,
                            end_reason: str) -> Optional[Dict[str, Any]]:
        if c['cues'] == 0 and c['other_cues'] > 0:
            logger.debug("[BEHAVIOR-EVENTS] coach activation served only run_trick/mission cues; no coach_session row")
            return None
        start = float(c['start'])
        if end < start:
            end = start
        dog = c.get('dog_id') or None
        # No session dog (Coach started with no dog selected): the row still
        # ships, dog_id null + id_method "none" (ROBOT-STATE v2 A6), instead
        # of being held in the outbox.
        return self.emitter.emit('coach_session', {
            'cues': c['cues'], 'successes': c['successes'], 'tricks': list(c['tricks']),
            'end_reason': end_reason, 'treats': c['treats'],
            'end': _iso(end), 'duration_s': round(min(end - start, 86400.0), 3),
        }, dog_id=dog, id_method='session' if dog else 'none', resolve_dog=False,
            ts=start, event_id=c['event_id'])

    # ------------------------------------------------------------- mode changes
    # ROBOT-STATE v2 E1 (2026-11-19, supersedes the 2026-11-18 brief): one
    # `mode_change` within 1000 ms of every change of state.mode, whatever
    # caused it. dog_id is null ALWAYS;
    #   data {mode, previous_mode, session_dog_id, source, reason,
    #         command_id (or null), previous_duration_s}
    # `mode` is one of the five contract modes. Internal modes outside the
    # five (night_sentry, photography, emergency, shutdown) are "idle" (R6):
    # entering one from idle emits nothing; entering one from a session mode
    # emits the change to "idle". Sleep is not a mode.
    # One row is also sent at service start (the mode the robot comes up in,
    # previous_mode null) so a period opens after every boot.

    def _open_mode_segment(self) -> None:
        session_dog = None
        try:
            from core.state import get_state, contract_mode
            st = get_state()
            mode = contract_mode(st.get_mode())
            session_dog = st.get_session_dog_id()
            start = float(getattr(st, 'mode_changed_time', 0) or 0) or time.time()
            st.subscribe('mode_change', self._on_mode_change)
        except Exception as e:
            logger.debug(f"[BEHAVIOR-EVENTS] mode listener unavailable: {e}")
            mode, start = None, time.time()
        with self._lock:
            self._mode_seg = {'mode': mode, 'start': start}
        if mode:
            self._emit_mode_change(mode, start, previous=None, previous_duration_s=None,
                                   reason='service_start', session_dog_id=session_dog)

    def _emit_mode_change(self, mode: str, ts: float, previous: Optional[str],
                          previous_duration_s: Optional[float], reason: Optional[str],
                          session_dog_id: Optional[str] = None, source: str = 'robot',
                          command_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        row = {'mode': mode, 'previous_mode': previous, 'session_dog_id': session_dog_id,
               'source': source, 'reason': reason, 'command_id': command_id,
               'previous_duration_s': (round(previous_duration_s, 3)
                                       if previous_duration_s is not None else None)}
        try:
            return self.emitter.emit('mode_change', row, resolve_dog=False, ts=ts)
        except Exception as e:
            logger.error(f"[BEHAVIOR-EVENTS] mode_change emit failed: {e}")
            return None

    def _on_mode_change(self, data: Dict[str, Any]) -> None:
        """core.state listener (runs on its own thread)."""
        try:
            from core.state import contract_mode
            now = float(data.get('timestamp') or time.time())
            new_mode = data.get('mode') or contract_mode(data.get('new_mode'))
            with self._lock:
                seg = getattr(self, '_mode_seg', None)
                if seg and seg.get('mode') == new_mode:
                    return                      # internal change, same contract mode (R6)
                self._mode_seg = {'mode': new_mode, 'start': now}
            prev = (seg or {}).get('mode') or data.get('contract_previous_mode')
            prev_dur = max(0.0, now - float(seg['start'])) if seg else None
            self._emit_mode_change(new_mode, now, prev, prev_dur,
                                   data.get('contract_reason', data.get('reason')),
                                   session_dog_id=data.get('session_dog_id'),
                                   source=data.get('source') or 'robot',
                                   command_id=data.get('command_id'))
        except Exception as e:
            logger.error(f"[BEHAVIOR-EVENTS] mode_change handler: {e}")

    def _close_mode_segment(self, end: float, next_mode: Optional[str], reason: Optional[str],
                            previous: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Service stop: the robot leaves its mode. A stopped robot is not in
        any of the five modes, so this is reported as the change to "idle"
        (reason says why); nothing is sent when it already was idle."""
        from core.state import contract_mode
        next_mode = contract_mode(next_mode)
        with self._lock:
            seg = getattr(self, '_mode_seg', None)
            self._mode_seg = None
        if not seg or not seg.get('mode') or seg.get('mode') == next_mode:
            return None
        return self._emit_mode_change(next_mode, end, seg['mode'],
                                      max(0.0, end - float(seg['start'])), reason)

    def _open_iv(self, data: Dict[str, Any], now: float) -> None:
        self._iv_open = {'time': now, 'level': int(data.get('escalation_level') or 1),
                         'dog_id': data.get('dog_id'), 'dog_name': data.get('dog_name'),
                         'episode_id': self.current_episode_id()}

    # Silent Guardian announces one intervention start twice, back to back:
    # sg_intervention_record {phase: triggered}, then sg_escalation.
    IV_SAME_START_S = 2.0

    def on_sg_escalation(self, data: Dict[str, Any], now: float) -> None:
        with self._lock:
            iv = self._iv_open
            if iv is not None:
                same_dog = (data.get('dog_id') or None) == (iv.get('dog_id') or None)
                if same_dog and 0 <= now - iv['time'] <= self.IV_SAME_START_S:
                    # The same intervention: fill it in, do not close it.
                    if data.get('escalation_level'):
                        iv['level'] = int(data['escalation_level'])
                    if data.get('dog_name') and not iv.get('dog_name'):
                        iv['dog_name'] = data['dog_name']
                    return
                # An earlier intervention never got its outcome.
                self._emit_intervention(now, quiet=False, treat_given=False, music_played=False)
            self._open_iv(data, now)

    def on_sg_intervention_record(self, data: Dict[str, Any], now: float) -> None:
        phase = data.get('phase')
        with self._lock:
            if phase == 'triggered':
                if self._iv_open is None:
                    self._open_iv(data, now)
                return
            if phase == 'outcome':
                if self._iv_open is None:
                    self._open_iv(data, now)
                self._emit_intervention(now, quiet=bool(data.get('quiet_achieved')),
                                        treat_given=bool(data.get('treat_given')),
                                        music_played=bool(data.get('music_played')))

    @staticmethod
    def intervention_kind(level: int, treat_given: bool, music_played: bool) -> str:
        """SG levels: 1 = quiet/no sound cue, 2 = voice cue, 3 = movement toward
        the dog (approach), 4 = quiet voice cue + calming music; a treat on
        quiet = treat. music only when a calming track really started; a
        level-4 intervention whose music never started is the voice cue it
        did give."""
        if treat_given:
            return 'treat'
        if music_played:
            return 'music'
        if level == 3:
            return 'approach'
        if level == 2 or level >= 4:
            return 'voice'
        return 'sound'

    def _emit_intervention(self, now: float, quiet: bool, treat_given: bool, music_played: bool) -> None:
        iv = self._iv_open
        if iv is None:
            return
        level = iv['level']
        self._iv_open = None
        self._iv_last_outcome_time = now
        self._settle_emitted = False
        self._settle_dog = iv.get('dog_id')
        self.emitter.emit('intervention', {
            'time': _iso(iv['time']), 'sg_level': level,
            'kind': self.intervention_kind(level, treat_given, music_played),
            'episode_id': iv.get('episode_id'),
            'result': 'quiet' if quiet else 'no_quiet',
            'music_played': bool(music_played), 'treat_given': bool(treat_given),
        }, dog_id=iv.get('dog_id'), dog_name=iv.get('dog_name'))

    def on_mission_end(self, subtype: str, data: Dict[str, Any], now: float) -> None:
        mid = data.get('mission_id')
        with self._lock:
            start, dog_id = self._mission_start.pop(mid, (None, data.get('dog_id')))
        if subtype == 'mission.stopped':
            result = 'aborted'
        else:
            result = 'success' if data.get('success', True) else 'fail'
        # Scheduler-started runs (relay missions setting / schedule_mission)
        # also carry the relay's mission id and the dog the schedule names.
        meta = None
        try:
            from core.mission_scheduler import get_mission_scheduler
            meta = get_mission_scheduler().run_meta(mid)
        except Exception:
            meta = None
        payload = {
            'mission_id': data.get('mission_name') or mid,
            'run_id': mid,
            'start': _iso(start) if start else None,
            'end': _iso(now),
            'result': result,
            'rewards_given': data.get('rewards_given'),
            'reason': data.get('reason'),
        }
        if data.get('kind'):
            payload['kind'] = data.get('kind')
        if meta:
            payload['schedule_mission_id'] = meta.get('mission_id')
            payload['schedule_id'] = meta.get('schedule_id')
            payload['scheduled'] = True
            dog_id = dog_id or meta.get('dog_id')
        elif data.get('schedule_mission_id'):
            payload['schedule_mission_id'] = data.get('schedule_mission_id')
            payload['scheduled'] = True
        self.emitter.emit('mission_run', payload, dog_id=dog_id)

    # ------------------------------------------------------------- bus: reward

    def _on_reward(self, event) -> None:
        try:
            if event.subtype == 'treat_dispensed':
                d = event.data or {}
                now = d.get('timestamp') or getattr(event, 'timestamp', None) or time.time()
                # One treat event per treat (2026-12-27: 6 treats dropped, 4
                # events sent — a dispense that drops 2, or re-dispenses, is
                # still one bus event with treats_dispensed = 2).
                try:
                    n_treats = max(1, int(d.get('treats_dispensed') or 1))
                except (TypeError, ValueError):
                    n_treats = 1
                if (d.get('reason') or '') == 'coaching_reward':
                    with self._lock:
                        if self._coach is not None:
                            self._coach['treats'] += n_treats
                for _extra in range(n_treats - 1):
                    self.emitter.emit('treat', {
                        'time': _iso(float(now)),
                        'source': treat_source(d.get('reason')),
                        'command_id': d.get('command_id'),
                        'reason': d.get('reason'),
                        'behavior': d.get('behavior') or None,
                        **({'evidence_id': d['evidence_id']} if d.get('evidence_id') else {}),
                    }, dog_id=d.get('dog_id'), dog_name=d.get('dog_name'), id_method=d.get('id_method'))
                self._emit_with_still('treat', {
                    'time': _iso(float(now)),
                    'source': treat_source(d.get('reason')),
                    'command_id': d.get('command_id'),
                    'reason': d.get('reason'),
                    'behavior': d.get('behavior') or None,
                    # Dog Identity v1 C4: links the treat to its evidence stills
                    **({'evidence_id': d['evidence_id']} if d.get('evidence_id') else {}),
                }, self.config['treat_still_delay_s'],
                    dog_id=d.get('dog_id'), dog_name=d.get('dog_name'), id_method=d.get('id_method'))
                self._emit_status(time.time(), force=False)
        except Exception as e:
            logger.error(f"[BEHAVIOR-EVENTS] reward handler: {e}")

    # ------------------------------------------------------------- bus: vision

    def _on_vision(self, event) -> None:
        if event.subtype != 'dog_detected' or not self.config.get('pacing_enabled', True):
            return
        try:
            d = event.data or {}
            bbox = d.get('bbox')
            if not bbox or len(bbox) < 4:
                return
            cx = (float(bbox[0]) + float(bbox[2])) / 2.0
            self.on_detection(d.get('dog_id') or 'dog', cx, float(d.get('timestamp') or time.time()),
                              dog_name=d.get('dog_name'))
        except Exception as e:
            logger.debug(f"[BEHAVIOR-EVENTS] vision handler: {e}")

    def _frame_width(self) -> float:
        try:
            from services.perception.detector import get_detector_service
            res = getattr(get_detector_service(), '_current_resolution', None)
            if res and res[0]:
                return float(res[0])
        except Exception:
            pass
        return self._frame_w

    def on_detection(self, dog_id: str, cx_px: float, now: float, dog_name: Optional[str] = None,
                     frame_w: Optional[float] = None) -> None:
        w = frame_w or self._frame_width()
        cx = cx_px / w if w else cx_px
        with self._lock:
            hist = self._pace_hist.setdefault(dog_id, deque())
            hist.append((now, cx))
            cutoff = now - self.config['pacing_window_s']
            while hist and hist[0][0] < cutoff:
                hist.popleft()
            self._pace_last_seen[dog_id] = now
            reversals, travel = self._pace_stats(hist)
            if dog_id not in self._pace_open:
                if (reversals >= self.config['pacing_min_reversals']
                        and travel >= self.config['pacing_min_travel_frames']):
                    self._pace_open[dog_id] = {'start': hist[0][0], 'reversals': reversals,
                                               'dog_name': dog_name}
                    logger.info(f"[BEHAVIOR-EVENTS] pacing open dog={dog_id} rev={reversals} travel={travel:.1f}")
            else:
                self._pace_open[dog_id]['reversals'] = max(self._pace_open[dog_id]['reversals'], reversals)
                if reversals < 2:
                    self._close_pacing(dog_id, now)

    def _pace_stats(self, hist) -> Tuple[int, float]:
        min_dx = self.config['pacing_reversal_min_dx']
        reversals, travel = 0, 0.0
        last_dir, seg = 0, 0.0
        pts = list(hist)
        for (t0, x0), (t1, x1) in zip(pts, pts[1:]):
            dx = x1 - x0
            travel += abs(dx)
            d = 1 if dx > 0 else (-1 if dx < 0 else 0)
            if d == 0:
                continue
            if d == last_dir or last_dir == 0:
                seg += abs(dx)
            else:
                if seg >= min_dx:
                    reversals += 1
                seg = abs(dx)
            last_dir = d
        return reversals, travel

    def _close_pacing(self, dog_id: str, now: float) -> None:
        info = self._pace_open.pop(dog_id, None)
        self._pace_hist.pop(dog_id, None)
        if not info:
            return
        self.emitter.emit('pacing', {'start': _iso(info['start']), 'end': _iso(now),
                                     'reversals': info['reversals']},
                          dog_id=dog_id, dog_name=info.get('dog_name'))

    # ------------------------------------------------------------- stills

    def capture_still_url(self) -> Optional[str]:
        """Capture a HUD-off still and upload it to the relay media store.
        Returns the download URL or None (no camera / no relay / upload failed)."""
        try:
            from services.media.photo_capture import get_photo_capture_service
            detector = None
            try:
                from services.perception.detector import get_detector_service
                detector = get_detector_service()
            except Exception:
                pass
            res = get_photo_capture_service().capture_photo_safe(with_hud=False, detector=detector)
            if not res.get('success') or not res.get('filepath'):
                logger.debug(f"[BEHAVIOR-EVENTS] still capture failed: {res.get('error')}")
                return None
            from services.cloud import relay_client as rc_mod
            rc = rc_mod._relay_client
            if rc is None:
                return None
            # The relay links a still to its event only when data.image_url is
            # the relative download path its upload endpoint returned; it drops
            # an absolute URL (every treat / bark event showed has_photo false).
            from services.media.treat_evidence import relay_media_path
            return relay_media_path(rc.upload_media_sync(res['filepath'], 'image/jpeg'))
        except Exception as e:
            logger.debug(f"[BEHAVIOR-EVENTS] still failed: {e}")
            return None

    def _emit_with_still(self, etype: str, data: Dict[str, Any], delay_s: float, **kw) -> None:
        """Emit after capturing a still (in a worker, so bus callbacks never
        block). If stills are disabled or the capture/upload fails the event
        still goes out, just without image_url."""
        if not self.config.get('stills_enabled', True):
            self.emitter.emit(etype, data, **kw)
            return

        def _worker():
            try:
                if delay_s > 0:
                    time.sleep(delay_s)
                url = self.capture_still_url()
                if url:
                    data['image_url'] = url
            except Exception as e:
                logger.debug(f"[BEHAVIOR-EVENTS] still worker: {e}")
            self.emitter.emit(etype, data, **kw)

        threading.Thread(target=_worker, daemon=True, name=f"Still-{etype}").start()

    # ------------------------------------------------------------- status

    @staticmethod
    def frame_brightness() -> Optional[int]:
        """Mean camera frame brightness 0-255 (contract light_level)."""
        try:
            from services.perception.detector import get_detector_service
            frame = get_detector_service().get_last_frame()
            if frame is None:
                return None
            import numpy as np
            if frame.ndim == 3:
                # BGR -> luma
                b, g, r = frame[..., 0], frame[..., 1], frame[..., 2]
                lum = 0.114 * b.mean() + 0.587 * g.mean() + 0.299 * r.mean()
            else:
                lum = float(np.mean(frame))
            return int(max(0, min(255, round(float(lum)))))
        except Exception:
            return None

    def read_status(self) -> Dict[str, Any]:
        battery, docked, treats, mode = None, None, None, None
        dispenser_fields: Dict[str, Any] = {}
        try:
            from services.power.battery_monitor import get_battery_monitor
            bm = get_battery_monitor()
            battery = int(bm.get_percentage())
            docked = bool(getattr(bm, 'charging_detected', False))
        except Exception:
            pass
        try:
            from services.reward.dispenser import get_dispenser_service
            disp = get_dispenser_service()
            treats = int(disp.treats_remaining)
            # Beam truth: dispenser_state / treats_level / dispenser_state_since
            # (empty dict when the switch is off -> payload unchanged)
            dispenser_fields = disp.dispenser_status_fields()
        except Exception:
            pass
        asleep, selected, session, local = False, None, None, False
        try:
            from core.state import get_state
            st = get_state()
            mode = st.get_contract_mode()               # one of the five, never "sleep"
            selected, session = st.get_current_dog_id(), st.get_session_dog_id()
            local = st.selected_dog_changed_locally()
        except Exception:
            pass
        try:
            from services.power.sleep_manager import is_asleep
            asleep = bool(is_asleep())
        except Exception:
            pass
        out = {'battery': battery, 'mode': mode, 'asleep': asleep,
               'selected_dog_id': selected, 'selected_dog_changed_locally': local,
               'session_dog_id': session,
               'treats_remaining': treats, 'docked': docked,
               'light_level': self.frame_brightness(),
               **dispenser_fields}
        # Dog Identity v1 (C3, C14): 7 override / active-dog fields and
        # dog_identity_enabled:true while the flag is on; nothing while off.
        try:
            from core.dog_identity import status_fields
            extra = status_fields(session, selected)
            out.update(extra)
            # Relay brief 2026-12-01: light_level on a 0-100 scale. Only while
            # the flag is on, so the flag-off report is exactly as before (0-255).
            if extra and out.get('light_level') is not None:
                out['light_level'] = int(max(0, min(100, round(out['light_level'] * 100.0 / 255.0))))
        except Exception:
            pass
        # Frame Feed v1 (F5): four fields, always present, flag on or off.
        ff = {'frame_feed_enabled': False, 'frame_feed_saved_today': 0,
              'frame_feed_sent_today': 0, 'frame_feed_unsent': 0}
        try:
            from services.perception.frame_feed import get_frame_feed
            ff = get_frame_feed().status_fields()
        except Exception:
            pass
        out.update(ff)
        return out

    def _emit_status(self, now: float, force: bool) -> None:
        st = self.read_status()
        prev = self._last_status or {}
        changed = (self._last_status is None
                   or st['docked'] != prev.get('docked')
                   or st['treats_remaining'] != prev.get('treats_remaining')
                   or st['mode'] != prev.get('mode')
                   or st.get('asleep') != prev.get('asleep')
                   or st.get('selected_dog_id') != prev.get('selected_dog_id')
                   or st.get('selected_dog_changed_locally') != prev.get('selected_dog_changed_locally')
                   or st.get('session_dog_id') != prev.get('session_dog_id')
                   or st.get('dispenser_state') != prev.get('dispenser_state')
                   or st.get('override_id') != prev.get('override_id')
                   or st.get('active_dog_id') != prev.get('active_dog_id')
                   or st.get('dog_identity_enabled') != prev.get('dog_identity_enabled')
                   or (st['battery'] is not None and prev.get('battery') is not None
                       and abs(st['battery'] - prev['battery']) >= self.config['status_battery_delta']))
        if not (force or changed):
            return
        self._last_status, self._last_status_t = st, now
        self.emitter.emit('status', st, resolve_dog=False)

    def emit_status_now(self) -> Dict[str, Any]:
        self._emit_status(time.time(), force=True)
        return dict(self._last_status or {})

    # ------------------------------------------------------------- departure / arrival
    # Relay brief 2026-11-18: departure / arrival are no longer used. Nothing
    # is sent to the relay and nothing is triggered (on_departure music is
    # gone; music runs from services/cloud/music_triggers.py). The methods stay
    # so an older app build calling mark_departure still gets an answer.

    def mark_departure(self, dog_id: Optional[str] = None, method: str = 'app') -> Dict[str, Any]:
        logger.info("[BEHAVIOR-EVENTS] mark_departure ignored (departure/arrival retired 2026-11-18)")
        return {'ignored': True, 'reason': 'departure/arrival are no longer used'}

    def mark_arrival(self, dog_id: Optional[str] = None, method: str = 'app') -> Dict[str, Any]:
        logger.info("[BEHAVIOR-EVENTS] mark_arrival ignored (departure/arrival retired 2026-11-18)")
        return {'ignored': True, 'reason': 'departure/arrival are no longer used'}


_instance: Optional[BehaviorEventService] = None
_instance_lock = threading.Lock()


def get_behavior_event_service() -> BehaviorEventService:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = BehaviorEventService()
        return _instance
