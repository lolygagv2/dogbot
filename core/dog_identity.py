#!/usr/bin/env python3
"""Dog Identity v1 (shared contract 1.0, 2026-12-01): feature flag + override.

Everything here is behind the robot-profile key `dog_identity_enabled`
(default false). With it false nothing in this module is ever set, so every
reader gets None and the robot behaves exactly as before.

OVERRIDE (contract C2, C3): "act as if this dog is the selected dog for the
next N minutes". Held in RAM only: never written to disk or the database, so
it does not survive a restart. Counted down on the monotonic clock. One at a
time. It ends by: expiry, clear_dog_override, a different select_dog, a new
set_dog_override, or a process restart (no event for that one).
"""
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger('DogIdentity')

OVERRIDE_MIN_MINUTES = 5
OVERRIDE_MAX_MINUTES = 720
OVERRIDE_REASON_MAX_CHARS = 120
EXPIRY_CHECK_S = 0.5            # contract: checked at least once per second

STATUS_FIELDS = ('override_id', 'override_dog_id', 'override_expires_at',
                 'override_set_by', 'override_reason', 'active_dog_id', 'active_dog_source')

_enabled_override: Optional[bool] = None    # tests only


def enabled() -> bool:
    """Robot-profile key dog_identity_enabled (default false)."""
    if _enabled_override is not None:
        return _enabled_override
    try:
        from config.config_loader import get_config
        return bool(get_config().raw.get('dog_identity_enabled', False))
    except Exception:
        return False


def _iso_z(ts: float) -> str:
    from datetime import datetime, timezone
    return (datetime.fromtimestamp(ts, tz=timezone.utc)
            .isoformat(timespec='milliseconds').replace('+00:00', 'Z'))


class DogOverride:
    """The one in-memory override. Thread-safe."""

    def __init__(self, mono: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time):
        self._lock = threading.RLock()
        self._mono, self._wall = mono, wall
        self._o: Optional[Dict[str, Any]] = None
        self._ticker: Optional[threading.Thread] = None
        # Injected by tests; default sinks emit the relay event / status.
        self.on_event: Callable[[Dict[str, Any], str], None] = _emit_event
        self.on_change: Callable[[], None] = _push_status

    # ------------------------------------------------------------- readers

    def _live(self) -> Optional[Dict[str, Any]]:
        o = self._o
        if o is not None and self._mono() >= o['deadline']:
            return None                     # ended; the ticker emits "expired"
        return o

    def dog_id(self) -> Optional[str]:
        """override_dog_id while an override is active, else None."""
        with self._lock:
            o = self._live()
            return o['override_dog_id'] if o else None

    def fields(self) -> Dict[str, Any]:
        """The 5 override fields (all None when there is no override)."""
        with self._lock:
            o = self._live()
            keys = STATUS_FIELDS[:5]
            return {k: (o[k] if o else None) for k in keys}

    # ------------------------------------------------------------- writers

    def set(self, override_id: str, dog_id: str, minutes: int, set_by: str,
            reason: str) -> Dict[str, Any]:
        with self._lock:
            self._expire_if_due()
            if self._o is not None:
                self._end('cleared', 'replaced')
            now_wall = self._wall()
            self._o = {
                'override_id': str(override_id),
                'override_dog_id': str(dog_id),
                'override_expires_at': _iso_z(now_wall + minutes * 60.0),
                'override_set_by': str(set_by),
                'override_reason': str(reason),
                'minutes': int(minutes),
                'deadline': self._mono() + minutes * 60.0,
            }
            o = dict(self._o)
            self._start_ticker()
        logger.info(f"[OVERRIDE] set {o['override_id']} dog={o['override_dog_id']} "
                    f"minutes={minutes} by={set_by} until={o['override_expires_at']}")
        self.on_event(self._event_data(o, 'set', None), o['override_dog_id'])
        self.on_change()
        return {k: o[k] for k in ('override_id', 'override_dog_id', 'override_expires_at')}

    def clear(self, cleared_by: str) -> bool:
        """End the active override. False (and no event) when none is active."""
        with self._lock:
            self._expire_if_due()
            if self._o is None:
                return False
            self._end('cleared', cleared_by)
        self.on_change()
        return True

    def on_dog_selected(self, new_dog_id: Optional[str], current_dog_id: Optional[str]) -> None:
        """select_dog arrived. A DIFFERENT selected dog ends the override; the
        same value again (relay re-send on reconnect) leaves it alone."""
        if (new_dog_id or None) != (current_dog_id or None):
            self.clear('dog_selected')

    def tick(self) -> None:
        with self._lock:
            ended = self._expire_if_due()
        if ended:
            self.on_change()

    # ------------------------------------------------------------- internals

    def _expire_if_due(self) -> bool:
        if self._o is not None and self._mono() >= self._o['deadline']:
            self._end('expired', None)
            return True
        return False

    def _end(self, action: str, cleared_by: Optional[str]) -> None:
        """Lock held. Drop the override and emit its closing event."""
        o, self._o = self._o, None
        logger.info(f"[OVERRIDE] {action} {o['override_id']} dog={o['override_dog_id']} "
                    f"cleared_by={cleared_by}")
        self.on_event(self._event_data(o, action, cleared_by), o['override_dog_id'])

    @staticmethod
    def _event_data(o: Dict[str, Any], action: str, cleared_by: Optional[str]) -> Dict[str, Any]:
        return {'action': action, 'override_id': o['override_id'],
                'expires_at': o['override_expires_at'], 'minutes': o['minutes'],
                'set_by': o['override_set_by'], 'reason': o['override_reason'],
                'cleared_by': cleared_by}

    def _start_ticker(self) -> None:
        if self._ticker is not None and self._ticker.is_alive():
            return

        def _loop():
            while True:
                time.sleep(EXPIRY_CHECK_S)
                try:
                    self.tick()
                except Exception as e:
                    logger.error(f"[OVERRIDE] tick: {e}")
                with self._lock:
                    if self._o is None:
                        self._ticker = None
                        return

        self._ticker = threading.Thread(target=_loop, daemon=True, name='DogOverrideExpiry')
        self._ticker.start()


def _emit_event(data: Dict[str, Any], dog_id: str) -> None:
    try:
        from services.cloud.event_emitter import get_event_emitter
        get_event_emitter().emit('dog_override', data, dog_id=dog_id,
                                 id_method='explicit', resolve_dog=False)
    except Exception as e:
        logger.error(f"[OVERRIDE] event not emitted: {e}")


def _push_status() -> None:
    try:
        from services.cloud.behavior_events import get_behavior_event_service
        get_behavior_event_service().emit_status_now()
    except Exception as e:
        logger.debug(f"[OVERRIDE] status push: {e}")


_override: Optional[DogOverride] = None
_override_lock = threading.Lock()


def get_dog_override() -> DogOverride:
    global _override
    with _override_lock:
        if _override is None:
            _override = DogOverride()
        return _override


def override_dog_id() -> Optional[str]:
    """Cheap reader for the attribution / voice paths: None unless an override
    is active (always None while the feature flag is off)."""
    o = _override
    return o.dog_id() if o is not None else None


def active_dog(session_dog_id: Optional[str], selected_dog_id: Optional[str]) -> Tuple[Optional[str], str]:
    """Contract C2: (active_dog_id, active_dog_source), first match wins."""
    ov = override_dog_id()
    if ov:
        return ov, 'override'
    if session_dog_id:
        return session_dog_id, 'session'
    if selected_dog_id:
        return selected_dog_id, 'owner_selected'
    return None, 'none'


def status_fields(session_dog_id: Optional[str], selected_dog_id: Optional[str]) -> Dict[str, Any]:
    """Extra status keys while the flag is on; {} while it is off (so the
    status payload keeps exactly today's shape)."""
    if not enabled():
        return {}
    out = get_dog_override().fields()
    out['active_dog_id'], out['active_dog_source'] = active_dog(session_dog_id, selected_dog_id)
    out['dog_identity_enabled'] = True
    return out
