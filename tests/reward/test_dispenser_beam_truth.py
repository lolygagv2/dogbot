#!/usr/bin/env python3
"""Treat beam is the source of truth for the dispenser (2026-12-06).

Pull of 2026-12-06 (tb1): settings treats_loaded=-24 / treats_given=80 /
treat_capacity=44 (manual count, meaningless); 2026-10-11 every dispense
failed the beam (dispense_log confirmed=0, attempts=4) yet Silent Guardian
logged "Treat dispensed", counted it and started the cooldown; each failure
took ~37 s and left a sticky error until restart.

Fake motor + fake beam only — the dispenser motor is never driven (the live
service holds the GPIO lines anyway). Each numbered test maps to STEP 8 of the
task:
   1  ok, est 10, beam 1        -> ok, est 9, confirmed, given +1
   2  ok, est 10, beam 2        -> est 8, given +2, rewards.treats_dispensed 2
   3  ok, est 0, beam 1         -> est 43 (cap 44), "DISPENSER REFILL ASSUMED"
   4  ok, ladder 0, no stall    -> empty, est 0, unconfirmed, ladder attempts,
                                   one ERROR line, one dispenser_empty event
   5  empty, beam 0             -> 1 attempt, no anti-jam, < 12 s (real
                                   rotation time + real count window), no
                                   ERROR, no error event
   6  empty, beam 1             -> ok, est 43, "DISPENSER REFILLED", confirmed
   7  ok, stall, 0 treats       -> jammed
   8  SG quiet, unconfirmed     -> no treat count / cooldown, treat_given
                                   false, rewards success 0 / treats 0, praise
   9  SG quiet, confirmed       -> identical to pre-change behavior
  10  flag off                  -> tests 4 and 8 give the old results
  11  owner enters 30 in empty  -> ok, est 30
  12  restart with empty saved  -> still empty; test 6 still passes
  13  beam blocked 2.0 s at start -> sensor_fault; dispense assumed

Run: /home/morgan/dogbot/env_new/bin/python tests/reward/test_dispenser_beam_truth.py
"""
import logging
import os
import sys
import threading
import time
import types
from collections import deque
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import services.reward.dispenser as disp_mod                 # noqa: E402
from services.reward.dispenser import DispenserService, DispenseResult  # noqa: E402

CAP = 44


# ─── fakes ──────────────────────────────────────────────────────────────

class FakeStore:
    """Settings table + rewards rows, in memory (same API as core.store)."""

    def __init__(self, settings=None):
        self.settings = dict(settings or {})
        self.rewards = []

    def get_setting(self, key, default=None):
        return self.settings.get(key, default)

    def set_setting(self, key, value):
        self.settings[key] = value

    def log_reward(self, **kw):
        self.rewards.append(kw)


class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def lines(self, level=None):
        return [r.getMessage() for r in self.records
                if level is None or r.levelno == level]


def make_dispenser(store=None, beam_truth=True, state=None, est=None,
                   capacity=CAP, given=0, beam_level=1, real_timing=False):
    """DispenserService without hardware. The beam is active-low (1 = intact)."""
    d = DispenserService.__new__(DispenserService)
    d.logger = logging.getLogger(f'test-beam-truth-{id(d)}')
    d.logger.propagate = False
    d.logger.setLevel(logging.DEBUG)
    d.cap = LogCapture()
    d.logger.addHandler(d.cap)
    d.bus = mock.MagicMock()
    d.state = types.SimpleNamespace(mission=types.SimpleNamespace(name=None))
    d.store = store or FakeStore()
    d.store.settings.setdefault('treat_capacity', str(capacity))
    d.store.settings.setdefault('treats_given', str(given))
    if state is not None:
        d.store.settings['dispenser_state'] = state
        d.store.settings['dispenser_state_since'] = str(time.time() - 600)
    if est is not None:
        d.store.settings['treats_est_remaining'] = str(est)
    d.gpio_chip = 1
    d.uart = None
    d.initialized = True
    d.beam_enabled = True
    d.beam_pin = 7
    d.beam_active_low = True
    d.beam_timeout_s = 4.0
    d._beam_callback = None
    d._last_beam_break_mono = 0.0
    d._beam_breaks = deque(maxlen=256)
    d.BEAM_DEBOUNCE_S = 0.02
    d.COUNT_WINDOW_S = 6.0 if real_timing else 0.0
    d.DISPENSE_CAP = 2
    d.ANTIJAM_CAP = 6
    d.BEAM_HISTORY_N = 4
    d.BEAM_SUSPECT_MISSES = 3
    d._beam_history = deque(maxlen=4)
    d.beam_suspect = False
    d.beam_blocked_at_rest = False
    d.last_beam_check = None
    d.last_beam_calibration = None
    d.dispense_started_mono = 0.0
    d.empty_or_jammed = False
    d.last_unjam_count = 0
    d.last_wimz_dispense_id = None
    d.last_dispense_confirmed = 0
    d.treats_dispensed_today = 0
    d.last_dispense_time = 0.0
    d.last_dispense_mono = 0.0
    d.min_dispense_interval = 0.0
    d.daily_limit = 300
    d.last_refusal = None
    d.dog_treat_counts = {}
    d.dog_cooldowns = {}
    d.DEFAULT_CAPACITY = CAP
    d.treats_dispensed_session = 0
    d._empty_published = False
    d._dispense_lock = threading.Lock()
    d._refill_active = False
    d._refill_stop_requested = False
    d._dispense_active = False
    d._cancel_dispense = False
    d.beam_truth_cfg = beam_truth
    d.status_notifications = []
    d._notify_status_change = lambda: d.status_notifications.append(d.dispenser_state)
    d.read_beam_level = lambda: beam_level
    d._disable_motor = lambda: None

    d.steps_per_slot, d.step_delay, d.irun, d.microstepping = 137, 0.006, 31, 8
    with mock.patch.object(disp_mod, 'publish_reward_event'):
        d._load_treat_counter()
        if beam_truth:                 # as __init__: only when the switch is on
            d._load_dispenser_state()

    # Fake motor. Each rotation drops `script[i]` treats through the fake
    # beam. With real_timing it takes as long as a real slot advance does on
    # tb1 (137 steps x 2 x 6 ms + 0.2 s fall + 2 x 40 nudge steps x 8 ms + 0.1 s).
    d.rotations = 0
    d.antijam_runs = 0
    d.script = []
    d.stall_flags = []

    def drop(n):
        now = time.monotonic()
        for i in range(n):
            d._beam_breaks.append(now + 0.001 + i * 0.1)

    def rotate():
        d.rotations += 1
        if real_timing:
            time.sleep(137 * 2 * 0.006 + 0.2 + 2 * 40 * 0.008 + 0.1)
        n = d.script.pop(0) if d.script else 0
        drop(n)
        return True

    def antijam():
        d.antijam_runs += 1
        n = d.script.pop(0) if d.script else 0
        drop(n)
        return True

    d._rotate_carousel = rotate
    d._anti_jam_wiggle_inner = antijam
    d._check_tmc_diagnostics = lambda *a, **k: list(d.stall_flags)
    return d


def dispense(d, script, reason='manual', stall=False):
    """Run one dispense_treat with `script` treats per rotation. Returns
    (result, wimz-store mock, elapsed seconds)."""
    d.script = list(script)
    d.stall_flags = ['stallguard'] if stall else []
    with mock.patch.object(disp_mod, 'get_wimz_store') as gw, \
         mock.patch.object(disp_mod, 'publish_reward_event'):
        gw.return_value.log_dispense.return_value = 'disp-1'
        gw.return_value.get_or_create_dog.return_value = 'dog'
        t0 = time.monotonic()
        res = d.dispense_treat(dog_id='dog_1', reason=reason)
        return res, gw.return_value, time.monotonic() - t0


def error_events(wimz):
    return [c for c in wimz.log_event.call_args_list
            if len(c.args) >= 2 and c.args[1] == 'error']


def given(d):
    return int(d.store.settings['treats_given'])


# ─── dispenser tests 1-7, 11-13 ─────────────────────────────────────────

def test_01_ok_one_treat():
    d = make_dispenser(state='ok', est=10)
    res, _, _ = dispense(d, [1])
    assert isinstance(res, DispenseResult)
    assert res.confirmed is True and res.treats_counted == 1 and res.assumed is False
    assert res.dispenser_state == 'ok' and res.attempts == 1 and bool(res) is True
    assert d.dispenser_state == 'ok' and d.treats_est_remaining == 9
    assert given(d) == 1
    assert d.store.settings['treats_est_remaining'] == '9'


def test_02_ok_two_treats():
    d = make_dispenser(state='ok', est=10)
    res, _, _ = dispense(d, [2])
    assert res.confirmed and res.treats_counted == 2
    assert d.treats_est_remaining == 8 and given(d) == 2
    assert d.store.rewards[-1]['treats_dispensed'] == 2


def test_03_refill_assumed():
    d = make_dispenser(state='ok', est=0)
    res, _, _ = dispense(d, [1])
    assert res.confirmed and d.dispenser_state == 'ok'
    assert d.treats_est_remaining == CAP - 1 == 43
    assert any('DISPENSER REFILL ASSUMED' in m for m in d.cap.lines(logging.INFO))


def test_04_ladder_empty():
    d = make_dispenser(state='ok', est=5)
    res, wimz, _ = dispense(d, [0, 0, 0, 0])
    assert res.confirmed is False and res.treats_counted == 0 and bool(res) is False
    assert res.dispenser_state == 'empty' and d.dispenser_state == 'empty'
    assert d.treats_est_remaining == 0
    assert res.attempts == 4, "existing ladder: 3 rotations + anti-jam = 4"
    assert d.rotations == 3 and d.antijam_runs == 1
    errs = [m for m in d.cap.lines(logging.ERROR) if 'DISPENSER EMPTY/JAMMED' in m]
    assert len(errs) == 1, d.cap.lines(logging.ERROR)
    ev = error_events(wimz)
    assert len(ev) == 1 and ev[0].args[2]['code'] == 'dispenser_empty'
    assert d.store.settings['dispenser_state'] == 'empty'
    assert d.status_notifications == ['empty'], "status update on state change"
    assert d.empty_or_jammed is True


def test_05_probe_empty_no_treat():
    d = make_dispenser(state='empty', est=0, real_timing=True)
    res, wimz, elapsed = dispense(d, [0])
    assert d.rotations == 1 and d.antijam_runs == 0
    assert res.attempts == 1 and res.confirmed is False
    assert elapsed < 12.0, f"probe took {elapsed:.1f}s"
    assert d.dispenser_state == 'empty' and res.dispenser_state == 'empty'
    assert not d.cap.lines(logging.ERROR), d.cap.lines(logging.ERROR)
    assert not error_events(wimz)
    assert any('DISPENSER PROBE: no treat (state empty)' in m
               for m in d.cap.lines(logging.INFO))
    assert d.status_notifications == [], "no state change, no status push"
    print(f'    probe elapsed {elapsed:.1f}s')


def _check_refilled(d):
    res, _, _ = dispense(d, [1])
    assert res.confirmed is True and res.dispenser_state == 'ok'
    assert d.dispenser_state == 'ok' and d.treats_est_remaining == 43
    assert any('DISPENSER REFILLED: treat seen after empty' in m
               for m in d.cap.lines(logging.INFO))
    assert d.rotations == 1 and d.antijam_runs == 0
    assert d.empty_or_jammed is False
    return res


def test_06_refilled_from_empty():
    d = make_dispenser(state='empty', est=0)
    _check_refilled(d)
    assert d.status_notifications == ['ok']


def test_07_stall_jammed():
    d = make_dispenser(state='ok', est=12)
    res, wimz, _ = dispense(d, [0, 0, 0, 0], stall=True)
    assert res.confirmed is False and d.dispenser_state == 'jammed'
    assert res.dispenser_state == 'jammed'
    assert d.treats_est_remaining == 12, "jammed does not zero the estimate"
    assert len([m for m in d.cap.lines(logging.ERROR) if 'DISPENSER EMPTY/JAMMED' in m]) == 1


def test_11_owner_count_clears_empty():
    d = make_dispenser(state='empty', est=0)
    with mock.patch.object(disp_mod, 'publish_reward_event'):
        d.set_treat_count(30)
    assert d.dispenser_state == 'ok' and d.treats_est_remaining == 30
    assert d.store.settings['dispenser_state'] == 'ok'
    assert d.store.settings['treats_est_remaining'] == '30'


def test_12_restart_keeps_empty():
    store = FakeStore()
    d1 = make_dispenser(store=store, state='ok', est=3)
    dispense(d1, [0, 0, 0, 0])
    assert store.settings['dispenser_state'] == 'empty'
    # "restart": a new service over the same settings table, start beam check
    d2 = make_dispenser(store=store, beam_level=1)
    d2._beam_start_check(duration_s=2.0)
    assert d2.dispenser_state == 'empty' and d2.treats_est_remaining == 0
    assert d2.empty_or_jammed is True
    _check_refilled(d2)


def test_13_beam_blocked_at_start():
    d = make_dispenser(state='ok', est=20, beam_level=0)   # active-low: 0 = blocked
    t0 = time.monotonic()
    d._beam_start_check(duration_s=2.0)
    assert time.monotonic() - t0 >= 2.0
    assert d.dispenser_state == 'sensor_fault'
    assert any('DISPENSER BEAM FAULT: beam reads blocked at idle' in m
               for m in d.cap.lines(logging.ERROR))
    res, _, _ = dispense(d, [0, 0, 0])
    assert res.confirmed is True and res.assumed is True and res.treats_counted == 1
    assert d.rotations == 1, "stop after the first attempt the motor reports OK"
    assert d.treats_est_remaining == 20, "estimate untouched while sensor_fault"
    # next service start with a clear beam -> fault clears
    d.read_beam_level = lambda: 1
    d._beam_start_check(duration_s=2.0)
    assert d.dispenser_state == 'ok'


# ─── Silent Guardian tests 8, 9, 10 ─────────────────────────────────────

import modes.silent_guardian as sg_mod                       # noqa: E402
from modes.silent_guardian import SilentGuardianMode         # noqa: E402


class FakeDispenser:
    def __init__(self, result):
        self.result = result
        self.calls = []
        self.last_wimz_dispense_id = None
        self.last_dispense_confirmed = 0
        self.t_called = None

    def dispense_treat(self, **kw):
        self.t_called = time.monotonic()
        self.calls.append(kw)
        self.last_wimz_dispense_id = 'disp-77'
        self.last_dispense_confirmed = 1 if getattr(self.result, 'confirmed', bool(self.result)) else 0
        return self.result


def make_sg(result):
    sg = SilentGuardianMode.__new__(SilentGuardianMode)
    sg.bark_during_intervention = False
    sg.last_bark_time = 0.0
    sg.quiet_start_time = time.time() - 60
    sg.quiet_periods_achieved = 1
    sg.consecutive_interventions = 0
    sg.successful_quiets = 0
    sg.session_quiet_periods = []
    sg.current_escalation_level = 1
    sg.intervention_dog_id = 'dog_1'
    sg.intervention_dog_name = 'Elsa'
    sg.futility_pending_since = None
    sg.config = {'session_limits': {'max_treats': 11, 'min_time_between_treats': 120}}
    sg.treats_dispensed = 2
    sg.treat_eligible = True
    sg.last_treat_time = 0.0
    sg.treat_eligibility_cooldown = 600
    sg.led = None
    sg.dispenser = FakeDispenser(result)
    sg.store = FakeStore()
    sg.wimz_session_id = 'sess-1'
    sg.audio_started = []
    sg._play_audio = lambda f, wait=True: sg.audio_started.append((f, time.monotonic()))
    sg._stop_calming_music = lambda: None
    sg.outcomes = []
    sg._record_intervention = lambda phase, **kw: sg.outcomes.append(dict(kw, phase=phase))
    sg.attempts = []
    sg._log_quiet_attempt = lambda **kw: sg.attempts.append(kw)
    sg._protocol_cooldown = lambda: 120
    return sg


def run_give_reward(sg):
    cap = LogCapture()
    sg_mod.logger.addHandler(cap)
    old = sg_mod.logger.level
    sg_mod.logger.setLevel(logging.DEBUG)
    try:
        with mock.patch.object(sg_mod.time, 'sleep', lambda s: None):
            t0 = time.monotonic()
            sg._give_reward()
    finally:
        sg_mod.logger.removeHandler(cap)
        sg_mod.logger.setLevel(old)
    return cap, t0


def _unconfirmed():
    return DispenseResult(success=False, confirmed=False, treats_counted=0,
                          assumed=False, dispenser_state='empty', attempts=1)


def _confirmed():
    return DispenseResult(success=True, confirmed=True, treats_counted=1,
                          assumed=False, dispenser_state='ok', attempts=1)


def _sg_unprompted(result):
    sg = make_sg(result)
    sg.panic_active = False
    sg.unprompted_quiet_rewards = 0
    sg.last_unprompted_reward_time = 0.0
    sg.session_id = 9
    sg.wimz = mock.MagicMock()
    with mock.patch.object(sg_mod, 'publish_system_event') as pse:
        sg._reward_unprompted_quiet(time.time(), 12.0)
    payload = sg.wimz.log_event.call_args.args[2]
    return sg, payload, pse.call_args.args[1]


def test_08_sg_unconfirmed_praise_only():
    sg = make_sg(_unconfirmed())
    cap, t0 = run_give_reward(sg)
    assert sg.dispenser.calls, "dispense was attempted"
    assert sg.treats_dispensed == 2, "session treat count unchanged"
    assert sg.last_treat_time == 0.0 and sg.treat_eligible is True, "cooldown not started"
    assert not any('cooldown started' in m for m in cap.lines())
    assert any('Treat NOT dispensed (dispenser empty) - praise only' in m
               for m in cap.lines(logging.INFO))
    out = sg.outcomes[-1]
    assert out['treat_given'] is False and out['dispense_id'] == 'disp-77'
    assert sg.store.rewards[-1]['success'] == 0 and sg.store.rewards[-1]['treats_dispensed'] == 0
    assert sg.attempts[-1]['reward_dispensed'] == 0
    # praise started first, and within 1 s of the quiet decision
    assert sg.audio_started and sg.audio_started[0][0] == 'good.mp3'
    assert sg.audio_started[0][1] - t0 < 1.0
    assert sg.audio_started[0][1] <= sg.dispenser.t_called
    # SG_UNPROMPTED_QUIET path
    sgu, payload, bus = _sg_unprompted(_unconfirmed())
    assert sgu.treats_dispensed == 2 and sgu.treat_eligible is True and sgu.last_treat_time == 0.0
    assert payload['treat_given'] is False and payload['dispense_id'] == 'disp-77'
    assert bus['treat_given'] is False
    assert sgu.store.rewards[-1]['success'] == 0 and sgu.store.rewards[-1]['treats_dispensed'] == 0
    assert sgu.audio_started and sgu.audio_started[0][0] == 'good.mp3'


def _legacy_snapshot(sg, cap):
    return {
        'treats_dispensed': sg.treats_dispensed,
        'treat_eligible': sg.treat_eligible,
        'cooldown_started': sg.last_treat_time > 0,
        'cooldown_line': any('Treat dispensed (3 this session) - 10 min cooldown started' in m
                             for m in cap.lines(logging.INFO)),
        'treat_given': sg.outcomes[-1]['treat_given'],
        'dispense_id': sg.outcomes[-1]['dispense_id'],
        'reward_row': {k: sg.store.rewards[-1][k] for k in
                       ('behavior', 'success', 'treats_dispensed', 'mission_name')},
        'reward_dispensed': sg.attempts[-1]['reward_dispensed'],
        'audio': [a[0] for a in sg.audio_started],
    }


def test_09_sg_confirmed_unchanged():
    # Before this task the dispenser returned a plain True.
    sg_old = make_sg(True)
    cap_old, _ = run_give_reward(sg_old)
    sg_new = make_sg(_confirmed())
    cap_new, _ = run_give_reward(sg_new)
    old, new = _legacy_snapshot(sg_old, cap_old), _legacy_snapshot(sg_new, cap_new)
    assert old == new, (old, new)
    assert new['treats_dispensed'] == 3 and new['cooldown_line'] and new['treat_given'] is True
    assert new['reward_row'] == {'behavior': 'quiet', 'success': True,
                                 'treats_dispensed': 1, 'mission_name': 'silent_guardian'}
    u_old = _sg_unprompted(True)
    u_new = _sg_unprompted(_confirmed())
    assert u_old[1] == u_new[1] and u_old[2] == u_new[2]
    assert u_new[1]['treat_given'] is True and u_new[0].treats_dispensed == 3


def test_10_flag_off_old_behavior():
    # dispenser half of test 4: sticky error, plain bool back
    d = make_dispenser(beam_truth=False, est=5)
    res, wimz, _ = dispense(d, [0, 0, 0, 0])
    assert res is False and not isinstance(res, DispenseResult)
    assert d.empty_or_jammed is True and d.rotations == 3 and d.antijam_runs == 1
    assert any('sticky' in m for m in d.cap.lines(logging.ERROR))
    assert d.dispenser_state == 'ok', "state machine bypassed"
    assert 'dispenser_state' not in d.store.settings
    assert d.get_status().get('dispenser_state') is None
    # still sticky on the next call: full ladder again, no probe
    d.rotations = d.antijam_runs = 0
    res2, _, _ = dispense(d, [0, 0, 0, 0])
    assert res2 is False and d.rotations == 3 and d.antijam_runs == 1
    # SG half of test 8: an unconfirmed dispense (plain False) is counted
    sg = make_sg(False)
    cap, _ = run_give_reward(sg)
    assert sg.treats_dispensed == 3 and sg.last_treat_time > 0 and sg.treat_eligible is False
    assert any('cooldown started' in m for m in cap.lines(logging.INFO))
    assert sg.outcomes[-1]['treat_given'] is True
    assert sg.store.rewards[-1]['success'] is True and sg.store.rewards[-1]['treats_dispensed'] == 1


def test_status_fields():
    d = make_dispenser(state='ok', est=8)
    f = d.dispenser_status_fields()
    assert set(f) == {'dispenser_state', 'treats_level', 'dispenser_state_since'}
    assert f['treats_level'] == 'low'
    d.treats_est_remaining = 9
    assert d.dispenser_status_fields()['treats_level'] == 'ok'
    d._set_dispenser_state('jammed')
    assert d.dispenser_status_fields()['treats_level'] == 'empty'
    st = d.get_status()
    assert st['dispenser_state'] == 'jammed' and 'treats_remaining' in st


if __name__ == '__main__':
    import traceback
    fails = 0
    for _name, _fn in sorted(globals().items()):
        if _name.startswith('test_') and callable(_fn):
            try:
                _fn()
                print('PASS', _name)
            except Exception:
                fails += 1
                print('FAIL', _name)
                traceback.print_exc()
    print('failures:', fails)
    sys.exit(1 if fails else 0)
