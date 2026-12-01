#!/usr/bin/env python3
"""Dog Identity v1: override, active dog, flag (contract C2, C3, C14; brief R2, R4, R6).

Standalone, no hardware, no relay:
    python3 tests/cloud/test_dog_identity_override.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import core.dog_identity as di
import core.dog_profile_manager as dpm
import core.state as state_mod
from services.cloud.tool_dispatcher import ToolDispatcher

ELSA = '019f58ad-03c9-7aff-adae-b697fb058ffc'
BEZIK = '01a183fe-0169-7d8b-ac62-5d58727473bf'


class Clock:
    def __init__(self):
        self.mono, self.wall = 1000.0, 1796000000.0

    def advance(self, s):
        self.mono += s
        self.wall += s


class FakeState:
    def __init__(self):
        self.session, self.selected, self.markers = None, None, []

    def marker_dogs_within(self, s):
        return list(self.markers)

    def get_session_dog_id(self):
        return self.session

    def get_current_dog_id(self):
        return self.selected

    def set_current_dog(self, dog, name=None, changed_locally=None):
        self.selected = dog


class FakeProfiles:
    def resolve_app_dog_id(self, dog_id=None, dog_name=None, aruco_id=None):
        return dog_id if dog_id in (ELSA, BEZIK) else None

    def sole_app_dog_id(self):
        return None

    def get_all_profiles(self):
        return []


def setup(flag=True):
    clock, st, events, pushes = Clock(), FakeState(), [], []
    di._enabled_override = flag
    ov = di.DogOverride(mono=lambda: clock.mono, wall=lambda: clock.wall)
    ov.on_event = lambda data, dog: events.append((dog, dict(data)))
    ov.on_change = lambda: pushes.append(1)
    ov._start_ticker = lambda: None          # the test drives tick() itself
    di._override = ov
    state_mod.get_state = lambda: st
    dpm.get_dog_profile_manager = lambda: FakeProfiles()
    return clock, st, events, pushes, ov


def set_cmd(dog=ELSA, minutes=5, oid='ov-1', reason='test'):
    return ToolDispatcher._tool_set_dog_override(
        {'override_id': oid, 'dog_id': dog, 'minutes': minutes,
         'set_by': 'assistant:Claude', 'reason': reason}, None)


def actions(events):
    return [(e[1]['action'], e[1]['cleared_by']) for e in events]


def test_b1_set_reports_override_as_active_dog():
    clock, st, events, pushes, ov = setup()
    st.selected = BEZIK
    out = set_cmd()
    assert out['ok'] and out['override_dog_id'] == ELSA and out['active_dog_id'] == ELSA
    assert out['active_dog_source'] == 'override' and out['override_id'] == 'ov-1'
    assert out['override_expires_at'] == di._iso_z(clock.wall + 300) and out['override_expires_at'].endswith('Z')
    assert actions(events) == [('set', None)] and events[0][0] == ELSA and pushes
    assert events[0][1] == {'action': 'set', 'override_id': 'ov-1', 'expires_at': out['override_expires_at'],
                            'minutes': 5, 'set_by': 'assistant:Claude', 'reason': 'test', 'cleared_by': None}
    f = di.status_fields(st.session, st.selected)
    assert set(f) == set(di.STATUS_FIELDS) | {'dog_identity_enabled'} and f['dog_identity_enabled'] is True
    assert f['override_dog_id'] == ELSA and f['active_dog_source'] == 'override'
    assert st.selected == BEZIK                               # selected_dog_id untouched


def test_b2_b3_stamping_patches_session_and_owner_selected_only():
    clock, st, events, pushes, ov = setup()
    st.selected = BEZIK
    r = dpm.resolve_relay_dog
    assert r() == (BEZIK, 'owner_selected')
    set_cmd()
    assert r() == (ELSA, 'override')                          # was owner_selected
    st.session = BEZIK
    assert r() == (ELSA, 'override')                          # was session
    assert r(dog_id=BEZIK, id_method='explicit') == (BEZIK, 'explicit')   # B3: command names a dog
    st.markers = [BEZIK]
    assert r() == (BEZIK, 'qr')                               # marker read still wins
    st.markers, st.session, st.selected = [], None, None
    assert r() == (ELSA, 'override')                          # no session, nothing selected


def test_b4_expires_on_the_monotonic_clock():
    clock, st, events, pushes, ov = setup()
    st.selected = BEZIK
    set_cmd(minutes=5)
    clock.advance(299.0)
    clock.wall += 86400                                       # a wall-clock jump changes nothing
    ov.tick()
    assert di.override_dog_id() == ELSA
    clock.advance(1.0)
    assert di.override_dog_id() is None                       # readers see the end at once
    ov.tick()
    assert actions(events) == [('set', None), ('expired', None)]
    f = di.status_fields(st.session, st.selected)
    assert all(f[k] is None for k in di.STATUS_FIELDS[:5])
    assert (f['active_dog_id'], f['active_dog_source']) == (BEZIK, 'owner_selected')
    assert dpm.resolve_relay_dog() == (BEZIK, 'owner_selected')


def test_b5_nothing_is_persisted():
    setup()
    set_cmd()
    di._override = None                                       # what a restart leaves behind
    assert di.override_dog_id() is None
    src = open(di.__file__).read()
    assert 'open(' not in src and 'sqlite' not in src and 'json.dump' not in src


def test_b6_b7_select_dog_same_value_keeps_it_different_value_clears_it():
    clock, st, events, pushes, ov = setup()
    st.selected = BEZIK
    set_cmd()
    ToolDispatcher._tool_select_dog({'dog_id': BEZIK, '_transport': 'relay'}, None)   # re-send on reconnect
    assert di.override_dog_id() == ELSA and actions(events) == [('set', None)]
    ToolDispatcher._tool_select_dog({'dog_id': ELSA, '_transport': 'relay'}, None)
    assert di.override_dog_id() is None and st.selected == ELSA
    assert actions(events) == [('set', None), ('cleared', 'dog_selected')]


def test_replace_and_clear():
    clock, st, events, pushes, ov = setup()
    set_cmd(oid='ov-1')
    set_cmd(dog=BEZIK, oid='ov-2')
    assert actions(events) == [('set', None), ('cleared', 'replaced'), ('set', None)]
    assert [e[1]['override_id'] for e in events] == ['ov-1', 'ov-1', 'ov-2']
    out = ToolDispatcher._tool_clear_dog_override({'cleared_by': 'owner_app'}, None)
    assert out == {'ok': True, 'cleared': True} and actions(events)[-1] == ('cleared', 'owner_app')
    n = len(events)
    assert ToolDispatcher._tool_clear_dog_override({'cleared_by': 'owner_app'}, None) == {'ok': True, 'cleared': False}
    assert len(events) == n                                   # nothing emitted when none is active


def test_invalid_minutes_and_reason():
    setup()
    for bad in (4, 721, 0, -5, 60.0, '60', None, True):
        out = set_cmd(minutes=bad)
        assert out['ok'] is False and out['error']['code'] == 'invalid_minutes', bad
    assert set_cmd(minutes=5)['ok'] and set_cmd(minutes=720)['ok']
    assert set_cmd(reason='')['ok'] is False and set_cmd(reason='x' * 121)['ok'] is False


def test_r6_flag_off_refuses_and_adds_nothing():
    clock, st, events, pushes, ov = setup(flag=False)
    st.selected = BEZIK
    d = ToolDispatcher()
    assert set_cmd()['error']['code'] == 'feature_disabled'
    assert ToolDispatcher._tool_clear_dog_override({}, None)['error']['code'] == 'feature_disabled'
    assert d._tool_look_at({'pan_deg': 0, 'tilt_deg': 0}, None)['error']['code'] == 'feature_disabled'
    assert di.status_fields(st.session, st.selected) == {}    # status keeps today's shape
    assert events == [] and di.override_dog_id() is None
    assert dpm.resolve_relay_dog() == (BEZIK, 'owner_selected')


class FakeGimbal:
    """PanTiltService.look_to on tb5's numbers, with the servo call stubbed."""
    def __new__(cls):
        from services.motion.pan_tilt import PanTiltService
        import threading
        pt = PanTiltService.__new__(PanTiltService)
        pt.servo_initialized, pt.servo = True, object()
        pt._last_manual_move, pt._look_lock = 0.0, threading.Lock()
        pt._manual_camera_control = False
        pt.pan_limits, pt.tilt_limits = (-180, 268), (29, 290)
        pt.center_pan, pt.center_tilt, pt._tilt_down_sign = 46, 90, -1.0
        pt.current_pan, pt.current_tilt = 46, 90
        pt.LOOK_SPEED_DPS = 1e9                                # no waiting in the test

        def _move(pan, tilt, force=False):
            pt.current_pan, pt.current_tilt = pan, tilt
        pt._move_to_position = _move
        return pt


def test_d1_d2_look_to_is_absolute_and_clamped():
    pt = FakeGimbal()
    assert pt.look_to(30, 10) == {'ok': True, 'pan': 30.0, 'tilt': 10.0, 'limit_reached': False}
    assert (pt.current_pan, pt.current_tilt) == (16, 100)     # pan + = right = lower servo value; tilt up = higher
    assert pt.look_to(0, 0) == {'ok': True, 'pan': 0.0, 'tilt': 0.0, 'limit_reached': False}
    out = pt.look_to(999, 0)
    assert out['limit_reached'] is True and out['pan'] == 226.0 and pt.current_pan == -180
    assert pt._manual_camera_control is False                 # tracking hold released
    pt._look_lock.acquire()
    assert pt.look_to(0, 0) == {'ok': False, 'code': 'gimbal_busy'}


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print(f"PASS {name}")
    print("\nALL PASS")
