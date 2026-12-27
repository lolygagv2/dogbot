"""ToolDispatcher — relay commands with command_id (CONTRACT v2 FINAL, 2026-11-06).

Commands arrive as the existing WS command frame plus a `command_id`:
    {"type":"command", "command":"run_trick", "command_id":"c-123",
     "cue":"sit", "force":false, "timestamp":...}
and EVERY such command is answered exactly once with
    {"type":"command_result", "command_id", "command", "success", "result",
     "error", "duration_ms"}
(ROBOT-STATE v2, 2026-11-19: the key is "success", never "ok"; error is the
error code string or null, its human text is result.message). Unknown
command, busy, timeout and exceptions all produce a command_result.

Registered commands: dispense_treat, set_mode, select_dog, set_sleep,
play_sound{url|sound_id},
start_mission, go_to (not supported on this platform), standby, run_trick
{cue, force?}, take_photo{with_hud}, agent_utterance (record one utterance
and POST it to /agent/utterance).

Rules
  * Handlers run on a worker thread, never on the relay asyncio loop.
  * Single-flight: one command at a time (a second one answers busy). The
    slot is released only when the handler actually returns, so a timed-out
    run_trick can never overlap a new one. `standby` is preemptive.
  * Queueing (2026-11-18): `move` and `look` share the motion slot and QUEUE
    behind each other in arrival order instead of being refused, so
    turn_right 90, forward 30, tilt_down sent back to back run one after the
    other and each answers when its own motion has stopped. A command that
    cannot be queued answers robot_busy (move) / gimbal_busy (look) at once:
    the slot is held by something long (run_trick), the queue is full, or the
    wait would exceed QUEUE_MAX_WAIT_S. `move stop` and `standby` jump the
    queue: they cut the running motion and drop everything still waiting
    (those answer `cancelled`).
  * Every call is logged: `[TOOL] ...` in journald + a wimz `tool_call`
    event row (spec v0.8) via log_tool_call().

The same dispatcher serves /ws/local so the AP-mode app has parity.
"""
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger('ToolDispatcher')

Handler = Callable[[Dict[str, Any], threading.Event], Dict[str, Any]]


@dataclass
class ToolSpec:
    name: str
    handler: Handler
    timeout_s: float = 30.0
    preemptive: bool = False
    description: str = ''
    # Exclusivity group. Tools in the same group are single-flight with each
    # other (busy); tools with group=None run concurrently with everything.
    # 2026-11-07: audio playback (play_sound) held the one global slot and
    # take_photo got busy:"command play_sound is running". Only physical
    # motion (move, go_to, run_trick) is exclusive now.
    group: Optional[str] = None
    # queue=True: wait for the group's slot (FIFO) instead of answering busy.
    queue: bool = False
    # error code used when this command is refused because the slot is taken
    busy_code: str = 'busy'
    # args -> True when this particular call must jump the queue (move stop)
    urgent: Optional[Callable[[Dict[str, Any]], bool]] = None


MOTION = 'motion'
QUEUE_MAX_DEPTH = 4        # commands waiting behind the running one
QUEUE_MAX_WAIT_S = 20.0    # longest a queued command waits for its turn


class _Ticket:
    __slots__ = ('name', 'call_id', 'queue', 'state', 't0')

    def __init__(self, name: str, call_id: Optional[str], queue: bool):
        self.name, self.call_id, self.queue = name, call_id, queue
        self.state = 'waiting'          # waiting | granted | refused | flushed
        self.t0 = time.monotonic()


class _Gate:
    """One exclusive slot per group with a bounded FIFO of waiters."""

    def __init__(self):
        self._cond = threading.Condition()
        self.holder: Optional[_Ticket] = None
        self.waiting: list = []

    def enter(self, name: str, call_id: Optional[str], queue: bool) -> _Ticket:
        """Take the slot, or a place in the queue, or be refused. Never blocks.
        Called in arrival order (from the socket loop) so the queue is FIFO."""
        t = _Ticket(name, call_id, queue)
        with self._cond:
            if self.holder is None and not self.waiting:
                self.holder = t
                t.state = 'granted'
            elif (queue and self.holder is not None and self.holder.queue
                  and len(self.waiting) < QUEUE_MAX_DEPTH):
                self.waiting.append(t)
            else:
                t.state = 'refused'
        return t

    def wait(self, t: _Ticket, max_wait_s: float) -> str:
        """Block until the ticket is granted, flushed or has waited too long."""
        deadline = t.t0 + max_wait_s
        with self._cond:
            while t.state == 'waiting':
                left = deadline - time.monotonic()
                if left <= 0:
                    self.waiting.remove(t)
                    t.state = 'refused'
                    break
                self._cond.wait(left)
            return t.state

    def release(self, t: _Ticket) -> None:
        with self._cond:
            if self.holder is t:
                self.holder = None
                if self.waiting:
                    nxt = self.waiting.pop(0)
                    nxt.state = 'granted'
                    self.holder = nxt
                self._cond.notify_all()

    def flush(self) -> int:
        """Drop every waiting command (they answer `cancelled`)."""
        with self._cond:
            n = len(self.waiting)
            for t in self.waiting:
                t.state = 'flushed'
            self.waiting = []
            self._cond.notify_all()
            return n

    def wait_idle(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while self.holder is not None:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._cond.wait(left)
            return True

    def snapshot(self) -> Dict[str, Any]:
        with self._cond:
            return {'holder': self.holder.name if self.holder else None,
                    'queued': [{'name': t.name, 'id': t.call_id} for t in self.waiting]}


def _err(code: str, message: str, **extra) -> Dict[str, Any]:
    out = {'ok': False, 'error': {'code': code, 'message': message}}
    out.update(extra)
    return out


# ------------------------------------------------------------------ logging

def log_tool_call(name: str, args: Dict[str, Any], call_id: Optional[str],
                  duration_ms: int, ok: bool, error: Optional[str],
                  result_summary: Optional[str] = None) -> None:
    """journald line + wimz tool_call row. Never raises."""
    try:
        logger.info(f"[TOOL] name={name} command_id={call_id} ok={ok} duration_ms={duration_ms} "
                    f"args={json.dumps(args, default=str)[:300]} "
                    f"error={error!r}" + (f" result={result_summary[:600]}" if result_summary else ''))
    except Exception:
        pass
    try:
        from core.data.wimz_store import get_wimz_store
        get_wimz_store().log_event(None, 'tool_call', {
            'name': name, 'args': args, 'id': call_id, 'duration_ms': duration_ms,
            'ok': ok, 'error': error}, label_source='human')
    except Exception as e:
        logger.debug(f"tool_call wimz row failed: {e}")


SPEECH_WAIT_MAX_S = 15.0   # longest a treat waits for a relay voice clip to finish


def _relay_speech_active() -> bool:
    """True while a relay voice clip (play_sound url / PTT queue) is playing or queued."""
    try:
        from services.media.push_to_talk import get_push_to_talk_service
        ptt = get_push_to_talk_service()
        return bool(ptt.is_playing() or getattr(ptt, '_play_queue', None))
    except Exception:
        return False


def _wait_for_relay_speech(max_s: float, cancel: Optional[threading.Event] = None) -> float:
    """Block until relay speech has finished (or max_s / cancel). Returns seconds waited."""
    t0 = time.time()
    while _relay_speech_active() and time.time() - t0 < max_s:
        if cancel is not None and cancel.is_set():
            break
        time.sleep(0.1)
    return time.time() - t0


# ------------------------------------------------------------------ dispatcher

class ToolDispatcher:
    def __init__(self):
        self._tools: Dict[str, ToolSpec] = {}
        self._lock = threading.RLock()
        self._gates: Dict[str, _Gate] = {}
        self._running: Dict[int, Dict[str, Any]] = {}   # run_no -> {name, id, group, cancel, started}
        self._run_no = 0
        self._relay = None
        self._attached = False
        self._register_builtins()

    # ------------------------------------------------------------- registry

    def register(self, spec: ToolSpec) -> None:
        with self._lock:
            self._tools[spec.name] = spec
        logger.debug(f"[TOOL] registered {spec.name} (timeout {spec.timeout_s}s)")

    def register_tool(self, name: str, handler: Handler, timeout_s: float = 30.0,
                      preemptive: bool = False, description: str = '',
                      group: Optional[str] = None) -> None:
        self.register(ToolSpec(name, handler, timeout_s, preemptive, description, group))

    def _gate(self, group: str) -> _Gate:
        with self._lock:
            g = self._gates.get(group)
            if g is None:
                g = self._gates[group] = _Gate()
            return g

    def running(self, group: Optional[str] = None) -> list:
        """Snapshot of running commands (optionally one group), oldest first."""
        with self._lock:
            rows = [dict(r) for r in self._running.values() if group is None or r['group'] == group]
        for r in rows:
            r.pop('cancel', None)
        return sorted(rows, key=lambda r: r['started'])

    def has_tool(self, name: Optional[str]) -> bool:
        return bool(name) and name in self._tools

    def list_tools(self) -> Dict[str, Any]:
        with self._lock:
            tools = [{'name': s.name, 'timeout_s': s.timeout_s, 'preemptive': s.preemptive,
                      'group': s.group, 'description': s.description} for s in self._tools.values()]
        running = self.running()
        motion = [r for r in running if r['group'] == MOTION]
        return {'tools': sorted(tools, key=lambda t: t['name']),
                'busy': bool(motion),                       # motion slot held
                'current': motion[0] if motion else None,   # wire-compat
                'running': running,
                'queued': self._gate(MOTION).snapshot()['queued']}

    def attach(self, relay_client=None) -> None:
        """Wire late-bound tools (run_trick) and remember the relay."""
        self._relay = relay_client
        if self._attached:
            return
        self._attached = True
        try:
            from orchestrators.trick_runner import register_run_trick
            register_run_trick(self)
        except Exception as e:
            logger.error(f"[TOOL] run_trick not registered: {e}")

    # ------------------------------------------------------------- dispatch

    def dispatch(self, msg: Dict[str, Any], reply: Callable[[Dict[str, Any]], None]) -> None:
        """Non-blocking: validates, then runs the command on its own thread.

        msg: {"name"|"command": str, "id"|"command_id": str, "args": {...}}
        """
        name = msg.get('name') or msg.get('command') or msg.get('tool')
        call_id = msg.get('id') or msg.get('command_id')
        args = msg.get('args') or msg.get('arguments') or msg.get('params') or {}
        if not isinstance(args, dict):
            args = {'_raw': args}
        # Take the place in the motion queue HERE, on the caller's thread, so
        # commands queue in the order they arrived (threads would race).
        ticket = self._enter(name, call_id, args)
        # Moment of receipt on the monotonic clock (the transport passes the
        # time the frame arrived; else now).
        received = msg.get('received_mono') or time.monotonic()
        # Which connection the frame came in on: 'relay' | 'local' (AP / LAN).
        if msg.get('transport'):
            args['_transport'] = msg['transport']
        threading.Thread(target=self._run, args=(name, call_id, args, reply, ticket, received),
                         daemon=True, name=f"ToolCall-{name}").start()

    def _enter(self, name: Optional[str], call_id: Optional[str], args: Dict[str, Any]) -> Optional[_Ticket]:
        spec = self._tools.get(name) if name else None
        if spec is None or not spec.group or spec.preemptive or self._is_urgent(spec, args):
            return None
        return self._gate(spec.group).enter(name, call_id, spec.queue)

    @staticmethod
    def _is_urgent(spec: ToolSpec, args: Dict[str, Any]) -> bool:
        try:
            return bool(spec.urgent and spec.urgent(args))
        except Exception:
            return False

    def call(self, name: str, args: Optional[Dict[str, Any]] = None,
             call_id: Optional[str] = None, wait_s: Optional[float] = None) -> Dict[str, Any]:
        """Synchronous variant for REST / tests; returns the command_result frame."""
        box: Dict[str, Any] = {}
        done = threading.Event()

        def _reply(frame):
            box.update(frame)
            done.set()

        self._run(name, call_id, args or {}, _reply)
        done.wait(wait_s or 1.0)
        return box

    def cancel_current(self, wait_s: float = 3.0, group: Optional[str] = None) -> bool:
        """Cancel every running command (preemptive standby), or only one
        group's (move stop), drop whatever is queued behind it, and wait for
        the group(s) to drain. Ungrouped commands get the cancel event but
        are not waited on."""
        with self._lock:
            gates = {g: gt for g, gt in self._gates.items() if group is None or g == group}
        for g, gt in gates.items():
            n = gt.flush()
            if n:
                logger.info(f"[TOOL] dropped {n} queued {g} command(s)")
        with self._lock:
            rows = [r for r in self._running.values() if group is None or r['group'] == group]
        for r in rows:
            r['cancel'].set()
            logger.info(f"[TOOL] cancel requested for {r['name']} command_id={r['id']}")
        ok = True
        deadline = time.monotonic() + wait_s
        for gt in gates.values():
            ok = gt.wait_idle(max(0.0, deadline - time.monotonic())) and ok
        return ok

    def _run(self, name: str, call_id: Optional[str], args: Dict[str, Any],
             reply: Callable[[Dict[str, Any]], None], ticket: Optional[_Ticket] = None,
             received: Optional[float] = None) -> None:
        t0 = received or time.monotonic()      # duration_ms counts from receipt
        if isinstance(args, dict):
            args['_received_mono'] = t0
        spec = self._tools.get(name) if name else None
        result: Dict[str, Any]
        err: Optional[str] = None
        if call_id and isinstance(args, dict):
            args.setdefault('_command_id', call_id)
        if spec is None:
            result = _err('unknown_command', f"unknown command {name!r}",
                          available=sorted(self._tools))
            self._finish(name or '?', call_id, args, t0, result, result['error']['message'], reply)
            return

        if spec.preemptive:
            self.cancel_current(wait_s=3.0)

        gate: Optional[_Gate] = None
        queued_ms = 0
        if spec.group and self._is_urgent(spec, args):
            # e.g. move stop: cut the running motion, drop the queue, run now.
            self.cancel_current(wait_s=2.0, group=spec.group)
        elif spec.group:
            gate = self._gate(spec.group)
            if ticket is None:
                ticket = gate.enter(name, call_id, spec.queue)
            if ticket.state == 'waiting':
                logger.info(f"[TOOL] {name} command_id={call_id} queued behind "
                            f"{gate.snapshot()['holder']}")
            state = gate.wait(ticket, QUEUE_MAX_WAIT_S)
            queued_ms = int((time.monotonic() - ticket.t0) * 1000)
            if state == 'flushed':
                result = _err('cancelled', 'dropped from the queue by stop/standby before it started',
                              result='cancelled', group=spec.group)
                self._finish(name, call_id, args, t0, result, result['error']['message'], reply)
                return
            if state != 'granted':
                others = self.running(spec.group)
                cur = others[0]['name'] if others else '?'
                why = (f"command {cur} is running" if queued_ms < 50
                       else f"waited {queued_ms / 1000:.0f}s behind {cur}")
                result = _err(spec.busy_code, why, result='busy', running=cur, group=spec.group)
                self._finish(name, call_id, args, t0, result, result['error']['message'], reply)
                return

        # Command budget: execution must BEGIN within 1500 ms of receipt, or
        # the command is not executed at all ("expired"); never run late. The
        # usual cause is a robot that is asleep, going to sleep or still
        # waking: the wake is started and always completes, so the caller's
        # retry succeeds. set_sleep has its own budget; a stop (preemptive /
        # urgent) is never expired; time spent in the motion queue behind
        # another move is not counted (the queue is how back-to-back moves run).
        woke_s = None
        try:
            from services.power import sleep_manager as _sm
            exempt = name == 'set_sleep' or spec.preemptive or self._is_urgent(spec, args)
            deadline = t0 + _sm.COMMAND_START_BUDGET_S + (queued_ms / 1000.0)
            if not exempt:
                late_reason = None
                if not _sm.is_awake() and _sm.is_action_command(name, args):
                    w0 = time.monotonic()
                    awake = _sm.awake_within(f"command {name}", deadline)
                    woke_s = round(time.monotonic() - w0, 2)
                    if not awake:
                        late_reason = 'robot asleep; it is waking now, send the command again'
                elif time.monotonic() > deadline:
                    late_reason = 'robot was busy'
                if late_reason:
                    if gate is not None:
                        gate.release(ticket)
                    budget_ms = int(_sm.COMMAND_START_BUDGET_S * 1000)
                    result = _err('expired', f"not started within {budget_ms} ms of receipt: {late_reason}",
                                  result='expired', executed=False, asleep=not _sm.is_awake())
                    self._finish(name, call_id, args, t0, result, result['error']['message'], reply)
                    return
        except Exception as e:
            logger.error(f"[TOOL] command budget gate: {e}")

        cancel = threading.Event()
        with self._lock:
            self._run_no += 1
            run_no = self._run_no
            self._running[run_no] = {'name': name, 'id': call_id, 'group': spec.group,
                                     'cancel': cancel, 'started': time.time()}
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"Tool-{name}")
        released = threading.Event()

        def _release_when_done(fut):
            try:
                fut.result()
            except Exception:
                pass
            with self._lock:
                self._running.pop(run_no, None)
            if not released.is_set():
                released.set()
                if gate is not None:
                    gate.release(ticket)
            pool.shutdown(wait=False)

        future = pool.submit(spec.handler, args, cancel)
        future.add_done_callback(_release_when_done)
        try:
            out = future.result(timeout=spec.timeout_s)
            if not isinstance(out, dict):
                out = {'ok': True, 'value': out}
            out.setdefault('ok', True)
            if queued_ms >= 50:
                out['queued_ms'] = queued_ms       # time spent waiting for the command before it
            if woke_s is not None:
                out['woke_from_sleep_s'] = woke_s  # robot was asleep; this command woke it first
            result = out
            if not result.get('ok'):
                e = result.get('error')
                err = e.get('message') if isinstance(e, dict) else (str(e) if e else 'failed')
        except FutureTimeout:
            cancel.set()
            result = _err('timeout', f"{name} exceeded {spec.timeout_s:.0f}s", result='timeout')
            err = result['error']['message']
        except Exception as e:
            logger.exception(f"[TOOL] name={name} command_id={call_id} raised")
            result = _err('exception', str(e))
            err = str(e)
        self._finish(name, call_id, args, t0, result, err, reply)

    def _finish(self, name, call_id, args, t0, result, err, reply) -> None:
        duration_ms = int((time.monotonic() - t0) * 1000)
        summary = None
        try:
            summary = json.dumps({k: v for k, v in result.items() if k not in ('jpeg_b64', 'data', 'image')},
                                 default=str)
        except Exception:
            pass
        ok = bool(result.get('ok'))
        log_tool_call(name, args, call_id, duration_ms, ok, err, summary)
        payload = {k: v for k, v in result.items() if k not in ('ok', 'error')}
        error = None
        if not ok:
            e = result.get('error')
            if isinstance(e, dict):
                error = str(e.get('code') or 'error')
                if e.get('message'):
                    payload.setdefault('message', e['message'])
            else:
                error = str(e) if e else 'error'
        # ROBOT-STATE v2 section 4: "success" (never "ok"); error is a string or null.
        frame = {'type': 'command_result', 'command_id': call_id, 'command': name,
                 'success': ok, 'result': payload, 'error': error, 'duration_ms': duration_ms}
        try:
            reply(frame)
        except Exception as e:
            logger.error(f"[TOOL] reply failed for {name}: {e}")

    # ------------------------------------------------------------- built-ins

    def _register_builtins(self) -> None:
        self.register(ToolSpec('take_photo', self._tool_take_photo, self.PHOTO_REPLY_BUDGET_S + 2.0,
                               description='JPEG of the current camera frame (any mode); '
                                           'deferred via media upload if capture is slow'))
        self.register(ToolSpec('standby', self._tool_standby, 10.0, preemptive=True,
                               description='Stop audio and return to IDLE'))
        self.register(ToolSpec('set_sleep', self._tool_set_sleep, 10.0,
                               description='{asleep: true|false, source, reason}. true: stop sessions (mode idle), '
                                           'motors, gimbal, camera, Hailo, bark detection, mute audio, dim LEDs; '
                                           'WiFi, relay and commands stay up; not a shutdown. false: restore '
                                           'everything, mode stays idle, boot greeting. Answers {asleep, mode} at '
                                           'once; the hardware steps finish in the background'))
        self.register(ToolSpec('select_dog', self._tool_select_dog, 5.0,
                               description='{dog_id: uuid|null, source}: the dog chosen in the app '
                                           '(selected_dog_id). Answers {selected_dog_id}'))
        self.register(ToolSpec('dispense_treat', self._tool_dispense_treat, 75.0,   # retry ladder + unjam ~45 s, + speech wait
                               description='Dispense one treat (source app|agent|connector)'))
        self.register(ToolSpec('set_mode', self._tool_set_mode, 10.0,
                               description='{mode: idle|silent_guardian|coach|mission|manual, dog_id: uuid|null, '
                                           'source, reason}. Answers {mode, session_dog_id}. Any other mode '
                                           'value: invalid_mode'))
        self.register(ToolSpec('play_sound', self._tool_play_sound, 60.0,
                               description='Queue a relay-hosted url or a registry sound_id on the audio queue; '
                                           'replies at once (wait:true to block until played)'))
        self.register(ToolSpec('start_mission', self._tool_start_mission, 10.0,
                               description='Start a mission by id/name'))
        self.register(ToolSpec('schedule_mission', self._tool_schedule_mission, 10.0,
                               description='Persist a timer: {mission|mission_name, dog_id, fire_at ISO|epoch '
                                           '(one-shot) or start_time HH:MM + type once|daily|weekly [+days], '
                                           'mission_id? (relay id), end_time?, grace_s?}; survives restart'))
        self.register(ToolSpec('schedule_sync', self._tool_schedule_sync, 10.0,
                               description='Every scheduled mission with next_fire_at, last_run_at, last_result '
                                           '({dog_id?, enabled_only?})'))
        self.register(ToolSpec('cancel_mission', self._tool_cancel_mission, 15.0,
                               description='{mission_id}: delete that schedule (schedule_id | relay mission_id | '
                                           'mission_name) and stop its run if executing; "active" stops the '
                                           'running mission'))
        self.register(ToolSpec('move', self._tool_move, 12.0,  # 8 s turn budget / 5 s drive cap + settle
                               description='Bounded base move: {action: forward|back|turn_left|turn_right|stop, '
                                           'amount cm (cap 50) or deg (cap 90)}; replies when the robot has '
                                           'stopped; turns are camera closed-loop and `amount` in the reply is '
                                           'the degrees actually turned; queues behind a running move/look',
                               group=MOTION, queue=True, busy_code='robot_busy',
                               urgent=lambda a: str(a.get('action') or '').strip().lower() == 'stop'))
        self.register(ToolSpec('turn_calibrate', self._tool_turn_calibrate, 90.0,
                               description='One full spin to calibrate the camera heading scale: '
                                           '{surface?: name, direction?: turn_right|turn_left}; needs clear '
                                           'floor all round; saves state/turn_calibration.json',
                               group=MOTION, busy_code='robot_busy'))
        self.register(ToolSpec('look', self._tool_look, 8.0,
                               description='One gentle camera step: {action: pan_left|pan_right|tilt_up|tilt_down|'
                                           'center, degrees 5-45 (default 15)} -> {pan, tilt, limit_reached, '
                                           'moved_degrees}; queues behind a running move/look; gimbal_busy '
                                           'while the owner steers or a trick runs',
                               group=MOTION, queue=True, busy_code='gimbal_busy'))
        # Frame Feed v1 (contract 1.0, F4).
        self.register(ToolSpec('set_frame_feed', self._tool_set_frame_feed, 5.0,
                               description='{enabled: bool}: switch the dog-crop recorder on or off (kept '
                                           'across restarts) -> {frame_feed_enabled}'))
        self.register(ToolSpec('tag_burst', self._tool_tag_burst, 9.0,
                               description='{tag_text: 1-40 chars}: 6 s of dog crops at 5 fps tagged with the '
                                           'text -> {burst_id, frames_saved}; refused feature_disabled | '
                                           'invalid_tag_text | rate_limited (8 s apart, 100 a day)'))
        # Dog Identity v1 (contract 1.0). Refused with feature_disabled unless
        # the robot profile sets dog_identity_enabled.
        self.register(ToolSpec('look_at', self._tool_look_at, 25.0,
                               description='Absolute camera move: {pan_deg, tilt_deg} (pan + right, tilt + up, '
                                           '0,0 centre), clamped -> {pan, tilt, limit_reached}; same guards '
                                           'as look. Needs dog_identity_enabled',
                               group=MOTION, queue=True, busy_code='gimbal_busy'))
        self.register(ToolSpec('scan_for_dogs', self._tool_scan_for_dogs, 25.0,
                               description='{dog_id}: gimbal-only sweep, one crop per dog seen (sent as '
                                           'photo_upload scan_crop) -> {scan_id, partial, duration_ms, '
                                           'positions, light_level, ir_mode, detections[]}. idle / '
                                           'silent_guardian only; 1 per 30 s. Needs dog_identity_enabled'))
        self.register(ToolSpec('name_call', self._tool_name_call, 30.0,
                               description='{dog_id, dog_name, fallback_url}: play the owner recording in '
                                           'slot name_call_<dog_id>, else fallback_url -> {played, voice}. '
                                           'Needs dog_identity_enabled'))
        self.register(ToolSpec('set_dog_override', self._tool_set_dog_override, 5.0,
                               description='{override_id, dog_id, minutes 5-720, set_by, reason}: act for this '
                                           'dog until the time runs out (RAM only). Needs dog_identity_enabled'))
        self.register(ToolSpec('clear_dog_override', self._tool_clear_dog_override, 5.0,
                               description='{cleared_by}: end the dog override -> {cleared}. '
                                           'Needs dog_identity_enabled'))
        self.register(ToolSpec('go_to', self._tool_go_to, 5.0,
                               description='Navigate to a named place (not supported yet)', group=MOTION))
        self.register(ToolSpec('listen', self._tool_listen, self.LISTEN_MAX_S + 15.0,
                               description='Record {seconds<=15} from the mic (16 kHz mono WAV), tag with '
                                           'YAMNet, upload WAV; bark detection keeps running'))
        self.register(ToolSpec('agent_utterance', self._tool_agent_utterance, 60.0,
                               description='Record one utterance (WAV <=30 s), POST /agent/utterance, play reply'))
        self.register(ToolSpec('ultrasonic', self._tool_ultrasonic, 20.0,
                               description='Ultrasonic tweeter: {style: before_quiet|before_music|nonstop_barking} '
                                           'or {freq_hz, level_pct, duration_s, pulse_s?, gap_s?, alt_freq_hz?}; '
                                           '{action: status}. Needs ultrasonic_enabled on the robot; '
                                           '>=20 s between bursts (error cooldown + retry_after_s)'))
        self.register(ToolSpec('smart_plug', self._tool_smart_plug, 15.0,
                               description='WiFi smart plug (Adaptil diffuser): {action: on|off|toggle|status} — '
                                           'on/off/toggle is a manual override (the robot then never '
                                           'auto-switches it off); setup: {action: scan} lists Kasa plugs on '
                                           'the robot LAN, {action: configure, device_id, alias?, '
                                           'trigger_level?, auto_off_minutes?}, {action: remove}'))

    # The relay waits 10 s for a command_result. Capture normally takes
    # <1 s; if it has not finished inside this budget we answer at once with
    # ok:true + photo_id (pending:true), finish the capture in the background,
    # upload the JPEG to the relay media store as <photo_id>.jpg and announce
    # it with a WS `photo_ready` {command_id, photo_id, image_url} frame.
    PHOTO_REPLY_BUDGET_S = 8.0

    def _tool_take_photo(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        from core.data.ids import uuid7
        photo_id = uuid7()
        command_id = args.get('_command_id')
        with_hud = bool(args.get('with_hud', args.get('hud', True)))
        max_w = args.get('max_width')
        box: Dict[str, Any] = {}
        done = threading.Event()

        def _capture():
            try:
                box['res'] = self._capture_photo_blocking(with_hud)
            except Exception as e:
                box['res'] = {'success': False, 'error': str(e)}
            finally:
                done.set()

        t_start = time.monotonic()
        threading.Thread(target=_capture, daemon=True, name=f"Photo-{photo_id[:8]}").start()
        if done.wait(self.PHOTO_REPLY_BUDGET_S):
            res = box.get('res') or {'success': False, 'error': 'capture returned no result'}
            if not res.get('success'):
                return _err('capture_failed', str(res.get('error', 'capture failed')))
            out = self._photo_result(res, max_w, with_hud)
            out['photo_id'] = photo_id
            out['media_filename'] = f"{photo_id}.jpg"
            # Also park the JPEG in the relay media store as <photo_id>.jpg so
            # the relay can fetch by photo_id instead of the inline b64
            # (2026-11-07: relay answered no_image_returned to an ok:true
            # result that carried a 147 KB jpeg_b64).
            out['image_url'] = None
            if self._relay is not None and res.get('filepath'):
                try:
                    # Spend only what is left of the reply budget on the upload
                    # so capture + upload together stay inside the relay's wait.
                    remaining = self.PHOTO_REPLY_BUDGET_S - (time.monotonic() - t_start)
                    out['image_url'] = self._relay.upload_media_sync(
                        res['filepath'], 'image/jpeg', filename=f"{photo_id}.jpg",
                        timeout=max(1.0, remaining))
                except Exception as e:
                    logger.warning(f"[TOOL] take_photo media upload failed: {e}")
            return out

        # Slow capture: reply now, deliver later.
        logger.warning(f"[TOOL] take_photo slower than {self.PHOTO_REPLY_BUDGET_S:.0f}s; "
                       f"deferring photo_id={photo_id} command_id={command_id}")

        def _deliver():
            done.wait(60.0)
            res = box.get('res') or {'success': False, 'error': 'capture did not finish'}
            url = None
            if res.get('success') and self._relay is not None and res.get('filepath'):
                url = self._relay.upload_media_sync(res['filepath'], 'image/jpeg',
                                                    filename=f"{photo_id}.jpg")
            # Relay contract (2026-11-07, relay 2422577): photo_ready
            # {type, command_id, photo_id, image_url} is the FINAL result of
            # that command_id; nothing else may follow it. On failure send a
            # command_result error instead (no photo_ready, so it is still
            # the single final answer).
            if url:
                frame = {'type': 'photo_ready', 'command_id': command_id,
                         'photo_id': photo_id, 'image_url': url}
            else:
                err = str(res.get('error') or 'upload failed')
                frame = {'type': 'command_result', 'command_id': command_id, 'command': 'take_photo',
                         'success': False, 'result': {'photo_id': photo_id, 'message': err},
                         'error': 'capture_failed' if not res.get('success') else 'upload_failed',
                         'duration_ms': 0}
            if self._relay is not None:
                try:
                    self._relay.send_message(frame)
                except Exception as e:
                    logger.error(f"[TOOL] {frame['type']} send failed: {e}")
            logger.info(f"[TOOL] deferred take_photo {photo_id}: "
                        f"{'photo_ready ' + url if url else 'failed: ' + str(frame['result'].get('message'))}")

        threading.Thread(target=_deliver, daemon=True, name=f"PhotoDeliver-{photo_id[:8]}").start()
        # Interim reply: result.deferred=true tells the relay's waiters to
        # ignore this and keep waiting for photo_ready.
        return {'ok': True, 'deferred': True, 'pending': True, 'photo_id': photo_id,
                'with_hud': with_hud, 'media_filename': f"{photo_id}.jpg"}

    # Hard cap on the capture itself (frame copy -> JPEG -> SD write). The
    # safe wrapper returns success:false on timeout/exception; it never
    # raises and never touches the picamera2 handle (reads the detector's
    # locked last-frame copy only). Upload time is budgeted separately.
    PHOTO_CAPTURE_TIMEOUT_S = 5.0

    @classmethod
    def _capture_photo_blocking(cls, with_hud: bool) -> Dict[str, Any]:
        from services.media.photo_capture import get_photo_capture_service
        detector = None
        try:
            from services.perception.detector import get_detector_service
            detector = get_detector_service()
        except Exception:
            pass
        return get_photo_capture_service().capture_photo_safe(
            with_hud=with_hud, detector=detector, timeout_s=cls.PHOTO_CAPTURE_TIMEOUT_S)

    @staticmethod
    def _photo_result(res: Dict[str, Any], max_w, with_hud: bool) -> Dict[str, Any]:
        jpeg_b64 = res.get('data')
        width = height = None
        try:
            w, h = str(res.get('resolution', '')).lower().split('x')
            width, height = int(w), int(h)
        except Exception:
            pass
        if max_w and width and width > int(max_w) and jpeg_b64:
            try:
                import base64
                import cv2
                import numpy as np
                buf = np.frombuffer(base64.b64decode(jpeg_b64), np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                scale = int(max_w) / img.shape[1]
                img = cv2.resize(img, (int(max_w), int(img.shape[0] * scale)))
                ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    jpeg_b64 = base64.b64encode(enc.tobytes()).decode()
                    height, width = img.shape[0], img.shape[1]
            except Exception as e:
                logger.debug(f"take_photo resize skipped: {e}")
        dog_id = None
        try:
            from core.state import get_state
            st = get_state()
            dog_id = st.get_aruco_dog_within(5) or st.get_current_dog_id()
        except Exception:
            pass
        return {'ok': True, 'jpeg_b64': jpeg_b64, 'filename': res.get('filename'),
                'filepath': res.get('filepath'), 'width': width, 'height': height,
                'size_bytes': (len(jpeg_b64) * 3 // 4) if jpeg_b64 else 0,
                'with_hud': with_hud, 'timestamp': res.get('timestamp'), 'dog_id': dog_id}

    def _tool_standby(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        stopped: Dict[str, Any] = {}
        try:
            from services.media.push_to_talk import get_push_to_talk_service
            stopped['queued_clips'] = get_push_to_talk_service().clear_queue()
        except Exception:
            pass
        try:
            from services.media.usb_audio import get_usb_audio_service
            audio = get_usb_audio_service()
            if audio.is_busy():
                audio.stop()
                stopped['audio'] = True
        except Exception:
            pass
        from core.state import SystemMode, get_state
        from orchestrators.mode_fsm import get_mode_fsm
        fsm = get_mode_fsm()
        with self._mode_ctx(args):
            ok = fsm.set_mode_override(SystemMode.IDLE)
            if not ok:
                ok = fsm.force_mode(SystemMode.IDLE, 'standby command')
        if args.get('announce'):
            try:
                from services.media.usb_audio import get_usb_audio_service
                from services.media.sound_registry import get_sound_registry
                path = get_sound_registry().resolve('wimz/Wimz_standby')
                if path:
                    audio = get_usb_audio_service()
                    audio.wait_for_completion(4.0)
                    audio.play_file(path)
            except Exception as e:
                logger.debug(f"standby announce: {e}")
        return {'ok': bool(ok), 'mode': get_state().get_contract_mode(), 'stopped': stopped}

    @staticmethod
    def _tool_dispense_treat(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """source app (default) | agent | connector -> treat event data.source."""
        from services.reward.dispenser import get_dispenser_service
        source = str(args.get('source') or 'app').lower()
        reason = {'agent': 'agent', 'connector': 'connector', 'schedule': 'schedule'}.get(source, 'cloud_command')
        d = get_dispenser_service()
        # Let a relay voice clip finish first, so the carousel does not run over
        # the sentence that announces the treat (bounded; music is not waited for).
        waited = _wait_for_relay_speech(SPEECH_WAIT_MAX_S, cancel)
        if waited >= 0.2:
            logger.info(f"[TOOL] dispense_treat waited {waited:.1f}s for speech to finish")
        ok = d.dispense_treat(dog_id=args.get('dog_id'), dog_name=args.get('dog_name'),
                              reason=reason, command_id=args.get('_command_id'))
        # Beam truth (DispenseResult): add-only confirmed / treats_counted /
        # dispenser_state on every reply
        extra = ({'confirmed': ok.confirmed, 'treats_counted': ok.treats_counted,
                  'dispenser_state': ok.dispenser_state}
                 if getattr(ok, 'confirmed', None) is not None else {})
        if not ok:
            ref = getattr(d, 'last_refusal', None)
            if ref:
                # treat_cap_reached {used, cap, resets_at} | treat_rate | treat_window_closed
                return _err(ref['code'], ref['message'], used=ref['used'], cap=ref['cap'],
                            resets_at=ref['resets_at'], treats_remaining=d.treats_remaining,
                            **extra)
            if getattr(d, 'empty_or_jammed', False):
                code = ('dispenser_jammed' if extra.get('dispenser_state') == 'jammed'
                        else 'dispenser_empty')
                return _err(code, 'carousel empty or jammed',
                            treats_remaining=d.treats_remaining, **extra)
            return _err('dispense_blocked', 'dispense refused (busy or hardware)',
                        treats_remaining=d.treats_remaining, **extra)
        return {'ok': True, 'treats_remaining': d.treats_remaining,
                'treats_today': d.treats_dispensed_today, **extra}

    def _tool_look(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """look {action, degrees}: one bounded pan/tilt step (photo -> look -> photo).
        Never starts or touches video; the camera stays where it ends up."""
        action = str(args.get('action') or '').lower()
        if action not in ('pan_left', 'pan_right', 'tilt_up', 'tilt_down', 'center'):
            return _err('invalid_action', 'action must be pan_left|pan_right|tilt_up|tilt_down|center')
        degrees = 15.0
        if action != 'center' and args.get('degrees') is not None:
            try:
                degrees = float(args['degrees'])
            except (TypeError, ValueError):
                return _err('invalid_value', 'degrees must be a number from 5 to 45')
            if not 5.0 <= degrees <= 45.0:
                return _err('invalid_value', 'degrees must be from 5 to 45')
        try:
            from services.motion.pan_tilt import get_pantilt_service
            pt = get_pantilt_service()
        except Exception as e:
            return _err('unavailable', f'pan/tilt service not available: {e}')
        res = pt.look_step(action, degrees)
        if not res.get('ok'):
            code = res.get('code') or 'unavailable'
            msg = {'gimbal_busy': 'the camera is being steered right now',
                   'unavailable': 'camera servos are not initialised'}.get(code, code)
            return _err(code, msg)
        # Reply when the camera has physically arrived, not when the last
        # servo step was commanded.
        time.sleep(self.LOOK_SETTLE_S)
        return res

    LOOK_SETTLE_S = 0.25

    # ------------------------------------------------------------- Dog Identity v1

    # ---- Frame Feed v1 ---------------------------------------------------

    def _tool_set_frame_feed(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """set_frame_feed {enabled} (contract F4): write the key, apply at once,
        send status at once."""
        enabled = args.get('enabled')
        if not isinstance(enabled, bool):
            return _err('invalid_value', 'enabled must be true or false')
        from services.perception.frame_feed import get_frame_feed
        ff = get_frame_feed()
        before = ff.enabled()
        now_on = ff.set_enabled(enabled)
        logger.info(f"[FF] set_frame_feed enabled={enabled}")
        if before != now_on:
            try:
                from services.cloud.behavior_events import get_behavior_event_service
                get_behavior_event_service().emit_status_now()
            except Exception as e:
                logger.debug(f"[FF] status push: {e}")
        return {'ok': True, 'frame_feed_enabled': now_on}

    def _tool_tag_burst(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """tag_burst {tag_text} (contract F4). Runs on the command thread; the
        recording itself is done by the frame feed worker."""
        from services.perception.frame_feed import get_frame_feed
        out = get_frame_feed().tag_burst(args.get('tag_text'))
        refused = out.get('refused')
        if refused:
            logger.info(f"[FF] tag_burst refused: {refused}")
            return _err(refused, {'feature_disabled': 'frame feed is switched off on this robot',
                                  'invalid_tag_text': 'tag_text must be 1 to 40 characters',
                                  'rate_limited': 'one tag burst per 8 s, 100 a day',
                                  'robot_asleep': 'the robot is asleep; wake it first',
                                  'detection_unavailable': 'the camera or detector is not running'}
                        .get(refused, refused))
        logger.info(f"[FF] tag_burst burst_id={out['burst_id']} frames_saved={out['frames_saved']}")
        return {'ok': True, 'burst_id': out['burst_id'], 'frames_saved': out['frames_saved']}

    def _tool_look_at(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """look_at {pan_deg, tilt_deg} (contract C8): absolute, clamped."""
        from core import dog_identity
        if not dog_identity.enabled():
            return _err('feature_disabled', 'dog identity is switched off on this robot')
        try:
            pan_deg, tilt_deg = float(args.get('pan_deg')), float(args.get('tilt_deg'))
        except (TypeError, ValueError):
            return _err('invalid_value', 'pan_deg and tilt_deg must be numbers')
        if pan_deg != pan_deg or tilt_deg != tilt_deg:        # NaN
            return _err('invalid_value', 'pan_deg and tilt_deg must be numbers')
        try:
            from services.motion.pan_tilt import get_pantilt_service
            pt = get_pantilt_service()
        except Exception as e:
            return _err('unavailable', f'pan/tilt service not available: {e}')
        res = pt.look_to(pan_deg, tilt_deg)
        if not res.get('ok'):
            code = res.get('code') or 'unavailable'
            msg = {'gimbal_busy': 'the camera is being steered right now',
                   'unavailable': 'camera servos are not initialised'}.get(code, code)
            return _err(code, msg)
        time.sleep(self.LOOK_SETTLE_S)
        return res

    def _tool_scan_for_dogs(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """scan_for_dogs {dog_id} (contract C7). Refusals in the brief's order:
        feature_disabled, rate_limited, mode_busy, gimbal_busy."""
        rx_mono = args.get('_received_mono') or time.monotonic()
        from core import dog_identity
        from core.state import get_state
        from services.perception import dog_scan
        if not dog_identity.enabled():
            return _err('feature_disabled', 'dog identity is switched off on this robot')
        if dog_scan.rate_limited(rx_mono):
            return _err('rate_limited', 'one scan per 30 s')
        mode = get_state().get_contract_mode()
        if mode not in ('idle', 'silent_guardian'):
            return _err('mode_busy', f'scan is not allowed in {mode}')
        with self._lock:
            gate = self._gates.get(MOTION)
        if gate is not None and gate.snapshot().get('holder'):
            return _err('gimbal_busy', 'the robot is moving or the camera is being steered')
        res = dog_scan.run_scan(rx_mono, args.get('dog_id'), args.get('_command_id'))
        if not res.get('ok'):
            code = res.get('code') or 'unavailable'
            msg = {'gimbal_busy': 'the camera is being steered right now',
                   'unavailable': 'camera servos are not initialised'}.get(code, code)
            return _err(code, msg)
        return res

    def _tool_name_call(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """name_call {dog_id, dog_name, fallback_url} (contract C9 as amended
        2026-12-01). The relay enforces quiet hours and the 3-per-minute limit."""
        from core import dog_identity
        if not dog_identity.enabled():
            return _err('feature_disabled', 'dog identity is switched off on this robot')
        dog = args.get('dog_id')
        if not isinstance(dog, str) or not dog.strip():
            return _err('invalid_value', 'dog_id is required')
        dog = dog.strip()
        from services.media.sound_registry import get_sound_registry
        from services.media.usb_audio import get_usb_audio_service
        path = get_sound_registry().resolve(f"name_call_{dog}")
        if path:
            res = get_usb_audio_service().play_file(path)        # same path and volume as cues
            if not res.get('success'):
                return _err('play_failed', str(res.get('error')))
            voice = 'owner_recording'
        else:
            url = args.get('fallback_url')
            if not url:
                return _err('bad_request', 'no recording for this dog and no fallback_url')
            played = self._tool_play_sound({'url': url, 'kind': 'tts'}, cancel)
            if not played.get('ok'):
                return played
            voice = 'wimz_voice'
        try:
            from services.cloud.event_emitter import get_event_emitter
            get_event_emitter().emit('name_call', {
                'voice': voice, 'source': 'connector', 'command_id': args.get('_command_id')},
                dog_id=dog, id_method='explicit', resolve_dog=False)
        except Exception as e:
            logger.error(f"[TOOL] name_call event not emitted: {e}")
        return {'ok': True, 'played': True, 'voice': voice}

    @staticmethod
    def _tool_set_dog_override(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """set_dog_override (contract C2, C3). RAM only; selected_dog_id is not touched."""
        from core import dog_identity
        from core.state import get_state
        if not dog_identity.enabled():
            return _err('feature_disabled', 'dog identity is switched off on this robot')
        minutes = args.get('minutes')
        if (isinstance(minutes, bool) or not isinstance(minutes, int)
                or not dog_identity.OVERRIDE_MIN_MINUTES <= minutes <= dog_identity.OVERRIDE_MAX_MINUTES):
            return _err('invalid_minutes', 'minutes must be an integer from 5 to 720')
        dog = args.get('dog_id')
        reason = args.get('reason')
        override_id = args.get('override_id')
        if not isinstance(dog, str) or not dog.strip():
            return _err('invalid_value', 'dog_id is required')
        if not isinstance(override_id, str) or not override_id.strip():
            return _err('invalid_value', 'override_id is required')
        if (not isinstance(reason, str) or not reason.strip()
                or len(reason) > dog_identity.OVERRIDE_REASON_MAX_CHARS):
            return _err('invalid_value', 'reason is required, 1 to 120 characters')
        out = dog_identity.get_dog_override().set(
            override_id.strip(), dog.strip(), minutes, str(args.get('set_by') or 'assistant'), reason)
        st = get_state()
        out['active_dog_id'], out['active_dog_source'] = dog_identity.active_dog(
            st.get_session_dog_id(), st.get_current_dog_id())
        out['ok'] = True
        return out

    @staticmethod
    def _tool_clear_dog_override(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """clear_dog_override {cleared_by} -> {cleared}. Nothing emitted when none is active."""
        from core import dog_identity
        if not dog_identity.enabled():
            return _err('feature_disabled', 'dog identity is switched off on this robot')
        cleared = dog_identity.get_dog_override().clear(str(args.get('cleared_by') or 'owner_app'))
        return {'ok': True, 'cleared': bool(cleared)}

    @staticmethod
    def _tool_turn_calibrate(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        from services.motion.relay_move import get_relay_move
        direction = str(args.get('direction') or 'turn_right').lower()
        if direction not in ('turn_right', 'turn_left'):
            return _err('invalid_action', 'direction must be turn_right or turn_left')
        return get_relay_move().calibrate_turn(cancel, surface=str(args.get('surface') or 'default'),
                                               direction=direction)

    @staticmethod
    def _tool_ultrasonic(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """Ultrasonic tweeter (ultrasonic.py). {action: status} | {style} | {freq_hz, ...}.

        Refused unless the robot profile sets ultrasonic_enabled. Explicit bursts are
        capped at relay_max_level_pct (default 80, the highest level tested) and 5 s.
        The robot enforces >= 20 s between bursts: error 'cooldown' + retry_after_s.
        """
        import ultrasonic as u
        cfg = u.config()
        max_level = int(cfg.get('relay_max_level_pct', 80))
        if str(args.get('action') or '').lower() in ('status', 'get'):
            return {'ok': True, 'enabled': cfg['enabled'],
                    'available': Path(f'/proc/asound/{u.ULTRA_CARD}').exists(),
                    'styles': sorted(u.STYLES), 'freqs_hz': list(u.BURST_FREQS),
                    'max_level_pct': max_level, 'max_duration_s': u.MAX_DURATION_S,
                    'cooldown_s': max(u.MIN_COOLDOWN_S, float(cfg.get('cooldown_s', u.MIN_COOLDOWN_S)))}
        if not cfg['enabled']:
            return _err('ultrasonic_disabled', 'ultrasonic is switched off on this robot')
        source = str(args.get('source') or 'relay')
        who = {'dog_id': args.get('dog_id'), 'dog_name': args.get('dog_name')}
        try:
            if args.get('style'):
                res = u.play_style(str(args['style']), source=source, **who)
            elif args.get('freq_hz') is not None:
                res = u.burst(freq_hz=int(args['freq_hz']),
                              level_pct=min(max_level, int(args.get('level_pct', 40))),
                              duration_s=float(args.get('duration_s', 1.0)),
                              pulse_s=float(args.get('pulse_s') or 0.0),
                              gap_s=float(args.get('gap_s') or 0.2),
                              alt_freq_hz=args.get('alt_freq_hz'), source=source,
                              cooldown_s=cfg.get('cooldown_s', u.MIN_COOLDOWN_S), **who)
            else:
                return _err('bad_request', 'ultrasonic needs style, freq_hz or action=status',
                            styles=sorted(u.STYLES))
        except (TypeError, ValueError) as e:
            return _err('bad_request', str(e))
        if res.get('ok'):
            res.pop('settings', None)
            return res
        extra = {k: res[k] for k in ('retry_after_s', 'style') if k in res}
        code = {'disabled': 'ultrasonic_disabled'}.get(res.get('code'), res.get('code') or 'play_failed')
        return _err(code, str(res.get('reason')), **extra)

    @staticmethod
    def _tool_smart_plug(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """{action: on|off|toggle|status} (also {on: true|false} / {state: ...})."""
        from services.network.smart_plug import get_smart_plug_service
        svc = get_smart_plug_service()
        action = args.get('action', args.get('state'))
        if action is None and 'on' in args:
            action = 'on' if args.get('on') in (True, 1, 'on', 'true', '1') else 'off'
        action = str(action if action is not None else 'status').lower()
        if action in ('status', 'get'):
            return svc.status()          # {configured: false} when no plug is set up
        if action in ('scan', 'discover'):
            return svc.scan()
        if action == 'configure':
            return svc.configure(device_id=args.get('device_id'), alias=args.get('alias'),
                                 trigger_level=args.get('trigger_level'),
                                 auto_off_minutes=args.get('auto_off_minutes'),
                                 source=str(args.get('source') or 'relay'))
        if action == 'remove':
            return svc.remove(source=str(args.get('source') or 'relay'))
        return svc.set_manual(action, source=str(args.get('source') or 'relay'))

    @staticmethod
    def _mode_ctx(args: Dict[str, Any], default_source: str = 'relay'):
        """state.mode_context() for a command: who caused the mode change
        (mode_change data.source / reason / command_id) and its dog (R3)."""
        from core.state import get_state, contract_source
        dog = args.get('dog_id')
        if not dog or str(dog).lower() in ('null', 'none', 'unknown'):
            dog = None
        reason = args.get('reason')
        return get_state().mode_context(source=contract_source(args.get('source'), default_source),
                                        reason=str(reason) if reason else None,
                                        command_id=args.get('_command_id'),
                                        dog_id=str(dog) if dog else None)

    def _tool_set_sleep(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """ROBOT-STATE v2 C3. asleep=true forces mode idle and session_dog_id
        null first (R5) and answers at once (the hardware steps finish on
        their own thread; the next status event carries the outcome).
        asleep=false answers when the robot is awake, within 5000 ms; the mode
        stays idle."""
        from core.state import get_state
        from services.power.sleep_manager import get_sleep_manager
        want = args.get('asleep')
        if not isinstance(want, bool):
            return _err('bad_request', 'set_sleep needs data.asleep true or false')
        mgr = get_sleep_manager()
        ctx_args = dict(args)

        def _work():
            try:
                with self._mode_ctx(ctx_args):
                    label = str(ctx_args.get('reason') or ctx_args.get('source') or 'command')
                    (mgr.sleep if want else mgr.wake)(source=label)
            except Exception as e:
                logger.error(f"[TOOL] set_sleep {want} failed: {e}")

        if mgr.is_asleep_target() != want:
            mgr.note_target(want)
            threading.Thread(target=_work, daemon=True, name='SetSleep').start()
        if want:
            return {'ok': True, 'asleep': True, 'mode': 'idle'}
        # set_sleep false answers when the robot IS awake, within 5000 ms of
        # receipt (a wake sent while the robot is still going to sleep waits
        # for that to finish first).
        from services.power import sleep_manager as _sm
        deadline = float(args.get('_received_mono') or time.monotonic()) + _sm.WAKE_REPLY_BUDGET_S - 0.3
        while mgr.state != _sm.AWAKE and time.monotonic() < deadline and not cancel.is_set():
            time.sleep(0.02)
        if mgr.state == _sm.AWAKE:
            return {'ok': True, 'asleep': False, 'mode': get_state().get_contract_mode()}
        return _err('wake_timeout', 'not awake within 5000 ms; the wake is still running',
                    asleep=True, mode='idle')

    @staticmethod
    def _tool_select_dog(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """ROBOT-STATE v2 C2: the only writer of selected_dog_id."""
        from core.state import get_state
        dog = args.get('dog_id')
        if dog is not None and (not isinstance(dog, str) or not dog.strip()
                                or dog.strip().lower() in ('null', 'none')):
            dog = None
        name = None
        if dog:
            dog = dog.strip()
            try:
                from core.dog_profile_manager import get_dog_profile_manager
                for prof in get_dog_profile_manager().get_all_profiles():
                    if getattr(prof, 'dog_id', None) == dog:
                        name = getattr(prof, 'name', None)
                        break
            except Exception as e:
                logger.debug(f"[TOOL] select_dog name lookup: {e}")
        st = get_state()
        # selected_dog_changed_locally: true for a select_dog over the local /
        # AP connection, false for one from the relay (whatever the value).
        transport = args.get('_transport')
        # Dog Identity v1 C3: a DIFFERENT selected dog ends an active override
        # (the same value again, e.g. a re-send on reconnect, does not).
        try:
            from core import dog_identity
            if dog_identity.override_dog_id() is not None:
                dog_identity.get_dog_override().on_dog_selected(dog, st.get_current_dog_id())
        except Exception as e:
            logger.debug(f"[TOOL] select_dog override check: {e}")
        st.set_current_dog(dog, name, changed_locally={'local': True, 'relay': False}.get(transport))
        return {'ok': True, 'selected_dog_id': st.get_current_dog_id()}

    @staticmethod
    def _tool_set_mode(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """ROBOT-STATE v2 C1. Exactly the five modes; no aliases. No mode
        needs a dog (R1). session_dog_id = data.dog_id, else the selected dog,
        fixed on entry (R3); null in idle / manual (R4)."""
        from core.state import SystemMode, get_state, CONTRACT_MODES
        from orchestrators.mode_fsm import get_mode_fsm
        raw = args.get('mode')
        st = get_state()
        if raw not in CONTRACT_MODES:
            return _err('invalid_mode', f"mode {raw!r} is not one of {list(CONTRACT_MODES)}",
                        mode=st.get_contract_mode(), session_dog_id=st.get_session_dog_id())
        mode = SystemMode(raw)
        fsm = get_mode_fsm()
        with ToolDispatcher._mode_ctx(args):
            ok = fsm.set_mode_override(mode)
            if not ok:
                ok = fsm.force_mode(mode, 'relay set_mode')
        out = {'ok': bool(ok and st.get_contract_mode() == raw),
               'mode': st.get_contract_mode(), 'session_dog_id': st.get_session_dog_id()}
        if not out['ok']:
            out['error'] = {'code': 'mode_refused',
                            'message': f"robot stayed in {out['mode']} (mode locked or transition refused)"}
        return out

    def _tool_play_sound(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """{url} (relay asset, e.g. agent TTS: kind="tts") or {sound_id}.
        listen_after {conversation_id, seconds, turns_left} (relay brief
        2026-12-26): once the clip has played, open the mic for a spoken
        reply (services/media/agent_conversation.py). The result is still
        returned right away; without listen_after the mic is never opened."""
        from services.media.usb_audio import get_usb_audio_service
        audio = get_usb_audio_service()
        # Any new clip ends a conversation that is listening.
        try:
            from services.media.agent_conversation import peek_agent_conversation
            _conv = peek_agent_conversation()
            if _conv is not None:
                _conv.clip_starting()
        except Exception as e:
            logger.debug(f"[TOOL] conversation cancel: {e}")
        url, sound_id = args.get('url'), args.get('sound_id')
        # Default: enqueue and return (the PTT queue / pygame play in the
        # background). agent_utterance passes wait=True explicitly.
        wait = bool(args.get('wait', False))
        if url:
            data = None
            if self._relay is not None:
                data = self._relay.download_sync(url)
            if not data:
                return _err('download_failed', f"could not fetch {url}")
            fmt = (args.get('format') or url.rsplit('.', 1)[-1].split('?')[0] or 'mp3').lower()
            if fmt not in ('mp3', 'wav', 'aac', 'm4a', 'opus', 'ogg'):
                fmt = 'mp3'
            from services.media.push_to_talk import get_push_to_talk_service
            ptt = get_push_to_talk_service()
            # A TTS clip stops music / other audio, but never another relay clip
            # that is still speaking: it queues behind it (2026-11-11: a second
            # clip cut the first one off 6 s into a 15 s sentence). Only an
            # explicit interrupt=true cuts speech.
            # Right after a wake the fixed startup clip is still to play (it
            # starts ~1.5 s after the wake). A clip that arrives in that
            # window waits for it: otherwise the startup clip would cut the
            # relay's greeting, or the greeting would cut the startup clip.
            try:
                from services.power.sleep_manager import wait_for_greeting
                held = wait_for_greeting(10.0, cancel)
                if held >= 0.1:
                    logger.info(f"[TOOL] play_sound held {held:.1f}s for the wake greeting to finish")
            except Exception as e:
                logger.debug(f"[TOOL] greeting wait: {e}")
            interrupt = args.get('interrupt')
            if interrupt is None:
                interrupt = args.get('kind') == 'tts' and not _relay_speech_active()
            if interrupt:
                ptt.clear_queue()
                if audio.is_busy():
                    audio.stop()
            res = ptt.play_audio(data, fmt)
            if not res.get('success'):
                return _err('play_failed', str(res.get('error')))
            if wait:
                deadline = time.time() + 45
                time.sleep(0.5)
                while (ptt.is_playing() or audio.is_busy()) and time.time() < deadline and not cancel.is_set():
                    time.sleep(0.1)
            out = {'ok': True, 'played': 'url', 'bytes': len(data), 'kind': args.get('kind'),
                   'queued': not wait}
            if self._start_listen_after(args):
                out['listen_after'] = True
            return out
        if sound_id:
            from services.media.sound_registry import get_sound_registry
            path = get_sound_registry().resolve(sound_id)
            if not path:
                # Cue names without a group: try the default cue folder
                from services.media.voice_lookup import resolve_voice_file
                path = resolve_voice_file(str(sound_id), dog_id_override=args.get('dog_id'))
            if not path:
                return _err('unknown_sound', f"no sound for {sound_id!r}")
            res = audio.play_file(path)
            if not res.get('success'):
                return _err('play_failed', str(res.get('error')))
            if wait:
                audio.wait_for_completion(30.0)
            out = {'ok': True, 'played': 'sound_id', 'sound_id': sound_id, 'path': path, 'queued': not wait}
            if self._start_listen_after(args):
                out['listen_after'] = True
            return out
        return _err('bad_request', 'play_sound needs url or sound_id')

    def _start_listen_after(self, args: Dict[str, Any]) -> bool:
        """Start the listen-and-reply turn for a clip that carries
        listen_after. Never blocks and never fails the play_sound."""
        listen_after = args.get('listen_after')
        if not isinstance(listen_after, dict) or self._relay is None:
            return False
        try:
            from services.media.agent_conversation import get_agent_conversation
            return get_agent_conversation(self._relay).begin(listen_after)
        except Exception as e:
            logger.warning(f"[TOOL] listen_after not started: {e}")
            return False

    @staticmethod
    def _tool_start_mission(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        from orchestrators.mission_engine import get_mission_engine
        me = get_mission_engine()
        name = args.get('mission_id') or args.get('mission_name') or args.get('mission')
        if not name:
            return _err('bad_request', 'mission_id required', available=sorted(me.missions))
        if me.active_session:
            return _err('busy', 'a mission is already running')
        with ToolDispatcher._mode_ctx(args):
            ok = me.start_mission(str(name), dog_id=args.get('dog_id'))
        if not ok:
            return _err('start_failed', f"could not start {name!r}", available=sorted(me.missions))
        return {'ok': True, 'mission_id': name}

    # ---- mission scheduler (persisted timers, 2026-11-07) ------------------

    @staticmethod
    def _tool_schedule_mission(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        from core.schedule_manager import get_schedule_manager
        from core.mission_scheduler import get_mission_scheduler
        from orchestrators.mission_engine import get_mission_engine, MISSION_ALIASES
        me = get_mission_engine()
        name = args.get('mission') or args.get('mission_name') or args.get('type_name')
        if not name and args.get('mission_id') and str(args['mission_id']) in me.missions:
            name = args['mission_id']          # relay sent our mission name as the id
        if not name:
            return _err('bad_request', 'mission (mission name) required', available=sorted(me.missions))
        name = MISSION_ALIASES.get(str(name), str(name))
        if name not in me.missions:
            return _err('unknown_mission', f"mission {name!r} not loaded", available=sorted(me.missions))

        fire_at = args.get('fire_at') or args.get('at')
        start_time = args.get('start_time')
        times = args.get('times')
        if not fire_at and not start_time and isinstance(times, list) and times:
            start_time = str(times[0])
        if not fire_at and not start_time:
            return _err('bad_request', 'fire_at (ISO/epoch) or start_time HH:MM required')
        stype = args.get('schedule_type') or args.get('type')
        if fire_at:
            stype = 'once'
        elif not stype:
            stype = 'weekly' if args.get('days') or args.get('days_of_week') else 'daily'
        data = {
            'mission_name': name,
            'dog_id': str(args.get('dog_id') or 'unknown'),
            'name': args.get('name') or args.get('title') or f"{name} ({stype})",
            'type': stype,
            'start_time': start_time,
            'end_time': args.get('end_time'),
            'days_of_week': args.get('days_of_week') or args.get('days') or [],
            'enabled': args.get('enabled', True),
            'mission_id': args.get('mission_id'),
            'grace_s': args.get('grace_s'),
        }
        if fire_at:
            data['fire_at'] = fire_at
        res = get_schedule_manager().create_schedule(data)
        if not res.get('success'):
            return _err('bad_request', res.get('error', 'create failed'))
        sched = get_mission_scheduler()
        sched.poke()
        row = sched._sync_row(res['schedule'], __import__('core.mission_scheduler', fromlist=['_now'])._now())
        return {'ok': True, 'scheduled': True, 'scheduler_enabled': sched.enabled, **row}

    @staticmethod
    def _tool_schedule_sync(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        from datetime import datetime
        from core.mission_scheduler import get_mission_scheduler, _now
        sched = get_mission_scheduler()
        rows = sched.get_scheduled_missions(dog_id=args.get('dog_id'),
                                            include_disabled=not args.get('enabled_only', False))
        me = sched.mission_engine
        sess = me.active_session
        active = None
        if sess:
            meta = sched.run_meta(sess.mission_id) or {}
            active = {'mission_name': sess.mission.name, 'run_id': sess.mission_id, 'dog_id': sess.dog_id,
                      'kind': 'mission', 'id': meta.get('mission_id'), 'schedule_id': meta.get('schedule_id')}
        else:
            mr = sched.active_mode_run()
            if mr:
                active = {'mission_name': mr['mode'], 'run_id': mr['run_id'], 'dog_id': mr.get('dog_id'),
                          'kind': 'mode', 'id': mr.get('mission_id'), 'schedule_id': mr.get('schedule_id'),
                          'ends_at': datetime.fromtimestamp(mr['ends_at']).astimezone().isoformat(),
                          'remaining_s': max(0, int(mr['ends_at'] - time.time()))}
        return {'ok': True, 'missions': rows, 'count': len(rows),
                'scheduler': {'enabled': sched.enabled, 'now': _now().isoformat(),
                              'check_interval_s': sched.check_interval},
                'active': active}

    @staticmethod
    def _tool_cancel_mission(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        from core.mission_scheduler import get_mission_scheduler
        mid = args.get('mission_id') or args.get('schedule_id') or args.get('mission')
        if not mid:
            return _err('bad_request', 'mission_id required')
        return get_mission_scheduler().cancel(str(mid), stop_running=args.get('stop_running', True))

    LISTEN_MAX_S = 15.0

    def _tool_listen(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """listen {seconds}: PTT capture (16 kHz mono WAV, bark detector NOT
        paused) -> YAMNet top-5 + mean dBFS -> WAV to relay media store.
        Reply {labels:[{label, confidence}], mean_db, audio_url, seconds, bytes}."""
        import base64
        import shutil
        try:
            seconds = float(args.get('seconds') or args.get('duration_s') or 5)
        except (TypeError, ValueError):
            return _err('bad_args', 'seconds must be a number')
        seconds = max(1.0, min(seconds, self.LISTEN_MAX_S))

        from services.media.push_to_talk import get_push_to_talk_service
        ptt = get_push_to_talk_service()
        cap = ptt.capture_audio(seconds, max_duration=self.LISTEN_MAX_S, pause_bark=False)
        if not cap.get('success'):
            return _err('capture_failed', str(cap.get('error')))
        wav = base64.b64decode(cap['data'])

        # Park the WAV in the spec media tree + media_asset row
        filepath = None
        try:
            from core.data import get_wimz_store
            store = get_wimz_store()
            filepath = store.media_path_for(ext='wav')
            with open(filepath, 'wb') as f:
                f.write(wav)
            store.register_media(str(filepath), 'audio', codec='pcm_s16le',
                                 duration_ms=int(seconds * 1000),
                                 start_ts_ms=int((time.time() - seconds) * 1000),
                                 retention_class='ephemeral')
        except Exception as e:
            logger.warning(f"[TOOL] listen: media store write failed: {e}")
            import tempfile
            fd, tmp = tempfile.mkstemp(prefix='listen_', suffix='.wav')
            with open(fd, 'wb') as f:
                f.write(wav)
            filepath = tmp

        out: Dict[str, Any] = {'ok': True, 'seconds': seconds, 'bytes': len(wav),
                               'filepath': str(filepath), 'labels': [], 'mean_db': None, 'audio_url': None}
        try:
            from ai.yamnet_classifier import get_yamnet
            y = get_yamnet()
            if y.available():
                res = y.classify_wav(str(filepath), top_k=5)
                out['labels'], out['mean_db'] = res['labels'], res['mean_db']
            else:
                out['classifier_error'] = 'yamnet model missing'
        except Exception as e:
            logger.warning(f"[TOOL] listen: YAMNet failed: {e}")
            out['classifier_error'] = str(e)
            try:
                from ai.yamnet_classifier import read_wav_mono16k, mean_dbfs
                out['mean_db'] = mean_dbfs(read_wav_mono16k(str(filepath)))
            except Exception:
                pass

        if self._relay is not None:
            try:
                out['audio_url'] = self._relay.upload_media_sync(
                    str(filepath), 'audio/wav', filename=f"{Path(str(filepath)).stem}.wav", timeout=20.0)
            except Exception as e:
                logger.warning(f"[TOOL] listen: upload failed: {e}")
                out['upload_error'] = str(e)
        return out

    @staticmethod
    def _tool_move(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        from services.motion.relay_move import get_relay_move
        action = str(args.get('action') or '').strip().lower()
        amount = args.get('amount', args.get('cm', args.get('degrees')))
        # relay bd3290a also sends unit ("cm"|"deg"), speed ("creep") and source;
        # speed is always the slowest safe setting here regardless.
        return get_relay_move().execute(action, amount, cancel, unit=args.get('unit'))

    @staticmethod
    def _tool_go_to(args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        return _err('not_supported', 'go_to: no navigation/docking on this platform yet')

    def _tool_agent_utterance(self, args: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """Record one utterance (WAV <= 30 s) via the PTT capture path, POST
        multipart to /agent/utterance with HMAC + dog_id, play the returned
        audio_url (play_sound). The relay owns ASR/LLM/TTS."""
        from services.media.push_to_talk import get_push_to_talk_service, UTTERANCE_MAX_S
        ptt = get_push_to_talk_service()
        duration = min(float(args.get('duration_s') or 8), UTTERANCE_MAX_S)
        cap = ptt.capture_audio(duration, max_duration=UTTERANCE_MAX_S)
        if not cap.get('success'):
            return _err('capture_failed', str(cap.get('error')))
        import base64
        wav = base64.b64decode(cap['data'])
        if self._relay is None:
            return _err('no_relay', 'relay client not attached')
        dog_id = args.get('dog_id')
        if not dog_id:
            try:
                from core.dog_profile_manager import resolve_relay_dog
                dog_id, _ = resolve_relay_dog()
            except Exception:
                dog_id = None
        import aiohttp
        form = aiohttp.FormData()
        form.add_field('dog_id', str(dog_id or ''))
        form.add_field('device_id', str(self._relay.config.device_id))
        form.add_field('file', wav, filename='utterance.wav', content_type='audio/wav')
        try:
            status, body = self._relay.http_sync('POST', '/agent/utterance', data=form, timeout=45.0)
        except Exception as e:
            return _err('upload_failed', str(e))
        if not (200 <= status < 300) or not isinstance(body, dict):
            return _err('upload_failed', f"/agent/utterance -> {status}", status=status)
        out = {'ok': True, 'duration_s': duration, 'bytes': len(wav), 'dog_id': dog_id,
               'transcript': body.get('transcript'), 'reply_text': body.get('text') or body.get('reply_text')}
        audio_url = body.get('audio_url')
        if audio_url:
            play = self._tool_play_sound({'url': audio_url, 'kind': 'tts', 'wait': True}, cancel)
            out['played'] = play.get('ok', False)
            if not play.get('ok'):
                out['play_error'] = play.get('error')
        return out


_instance: Optional[ToolDispatcher] = None
_instance_lock = threading.Lock()


def get_tool_dispatcher() -> ToolDispatcher:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = ToolDispatcher()
        return _instance
