#!/usr/bin/env python3
"""BehaviorEventService derivations (CONTRACT v2 FINAL, 2026-11-06).

Drives the service with synthetic bus payloads and a fake clock and checks
the emitted rows: bark_episode (gap close, bark_count, peak_db, severity,
loudness gate), intervention (kind/result/episode_id), settle, pacing
(oscillation yes / straight walk no), treat source + command_id echo,
mission_run result names, status fields, mode_change segments,
trick_attempt rows + coach_session aggregation (2026-11-08).

Run: /home/morgan/dogbot/env_new/bin/python tests/cloud/test_behavior_events_derivation.py
Standalone (no pytest).
"""
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ['WIMZ_DATA_ROOT'] = tempfile.mkdtemp(prefix='bevtest_')

# Fake SG module so the loudness gate / playlist lookups don't touch hardware
sg_mod = types.ModuleType('modes.silent_guardian')
class _SG:
    config = {'bark_detection': {'loudness_threshold_db': -28}}
    calming_music_playing = False
    calming_track_starting = False
    def _get_calming_playlist(self):
        return ['songs/default/bach.mp3'], '/tmp'
sg_mod.get_silent_guardian_mode = lambda: _SG()
sys.modules['modes.silent_guardian'] = sg_mod

from services.cloud.behavior_events import BehaviorEventService, bark_severity, treat_source, _iso  # noqa: E402

FAILS = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


class FakeEmitter:
    def __init__(self):
        self.events = []

    def emit(self, etype, data, **kw):
        ev = {'type': etype, 'data': dict(data), 'kw': kw, 'id': kw.get('event_id') or f'fake-{len(self.events)}'}
        self.events.append(ev)
        return {'type': etype, 'dog_id': kw.get('dog_id'), 'id': ev['id'], 'data': data}

    def of(self, etype):
        return [e for e in self.events if e['type'] == etype]


def svc(stills=False):
    em = FakeEmitter()
    import tempfile
    s = BehaviorEventService(emitter=em, config={
        'status_period_s': 10_000, 'stills_enabled': stills, 'treat_still_delay_s': 0.05,
        'coach_open_file': os.path.join(tempfile.mkdtemp(prefix='coachsess_'), 'coach_session_open.json')})
    s.read_session_dog = lambda: 'dog-elsa'
    s.read_coach_end_reason = lambda: 'app'
    s.read_status = lambda: {'battery': 80, 'mode': 'idle', 'treats_remaining': 12, 'docked': False, 'light_level': 90}
    s.capture_still_url = lambda: 'https://relay/media/still.jpg'
    return s, em


def wait_for(em, etype, n=1, timeout=2.0):
    import time as _t
    end = _t.time() + timeout
    while _t.time() < end and len(em.of(etype)) < n:
        _t.sleep(0.02)
    return em.of(etype)


def test_bark_episode():
    s, em = svc()
    t = 1000.0
    s.on_bark({'loudness_db': -40}, t)                     # below gate -> ignored
    check(s._ep_start is None, "sub-threshold bark does not open an episode")
    for i in range(4):
        s.on_bark({'loudness_db': -20 + i, 'dog_id': 'aruco_1', 'dog_name': 'Bezik'}, t + i * 5)
    s.tick(t + 15 + 10)
    check(not em.of('bark_episode'), "episode stays open while gap < 30 s")
    s.tick(t + 15 + 31)
    eps = em.of('bark_episode')
    check(len(eps) == 1, "episode closed after 30 s gap")
    d = eps[0]['data']
    check(d['bark_count'] == 4 and d['peak_db'] == -17.0 and d['severity'] == 'med',
          f"bark_count/peak_db/severity ({d})")
    check(eps[0]['kw'].get('dog_id') == 'aruco_1' and eps[0]['kw'].get('event_id'), "episode carries dog and a pre-generated id")
    check(bark_severity(2, 10) == 'low' and bark_severity(9, 10) == 'med' and bark_severity(10, 10) == 'high'
          and bark_severity(2, 61) == 'high', "severity thresholds")


def test_intervention_and_settle():
    s, em = svc()
    t = 2000.0
    s.on_bark({'loudness_db': -20}, t)
    ep_id = s.current_episode_id()
    s.on_sg_escalation({'escalation_level': 2, 'dog_id': 'aruco_1'}, t + 5)
    s.on_sg_intervention_record({'phase': 'triggered', 'escalation_level': 2}, t + 5)
    check(not em.of('intervention'), "no intervention row until the outcome")
    s.on_sg_intervention_record({'phase': 'outcome', 'escalation_level': 2, 'quiet_achieved': True,
                                 'treat_given': False, 'music_played': False}, t + 65)
    iv = em.of('intervention')
    check(len(iv) == 1 and iv[0]['data']['kind'] == 'voice' and iv[0]['data']['result'] == 'quiet'
          and iv[0]['data']['sg_level'] == 2, f"L2 quiet -> kind=voice result=quiet ({iv[0]['data'] if iv else None})")
    check(iv and iv[0]['data']['episode_id'] == ep_id, "intervention references the open bark episode id")
    # settle 300 s after outcome with no barks
    s.tick(t + 65 + 299)
    check(not em.of('settle'), "no settle before 300 s calm")
    s.tick(t + 65 + 301)
    st = em.of('settle')
    check(len(st) == 1 and st[0]['data']['calm_seconds'] == 300
          and st[0]['data']['seconds_since_last_intervention'] >= 300, "settle emitted once after 300 s calm")
    s.tick(t + 65 + 400)
    check(len(em.of('settle')) == 1, "settle not repeated")

    # kinds
    k = BehaviorEventService.intervention_kind
    check(k(1, False, False) == 'sound' and k(3, False, False) == 'approach' and k(4, False, False) == 'voice'
          and k(4, False, True) == 'music' and k(4, True, True) == 'treat'
          and k(2, True, False) == 'treat' and k(2, False, True) == 'music', "intervention kind mapping")
    # L4 no quiet
    s.on_sg_escalation({'escalation_level': 4}, t + 1000)
    s.on_sg_intervention_record({'phase': 'outcome', 'escalation_level': 4, 'quiet_achieved': False,
                                 'music_played': True}, t + 1300)
    iv = em.of('intervention')
    check(iv[-1]['data']['kind'] == 'music' and iv[-1]['data']['result'] == 'no_quiet', "L4 music no_quiet")
    # outcome never arrives -> unknown closes after timeout
    s.on_sg_escalation({'escalation_level': 1}, t + 2000)
    s.tick(t + 2000 + 901)
    check(em.of('intervention')[-1]['data']['result'] == 'no_quiet' and em.of('intervention')[-1]['data']['kind'] == 'sound',
          "intervention without outcome closes as no_quiet after 15 min")


def test_pacing():
    s, em = svc()
    t = 3000.0
    # oscillate across 60% of the frame every 2 s for 40 s
    for i in range(21):
        cx = 200 if i % 2 == 0 else 1000
        s.on_detection('dog_0', cx, t + i * 2, frame_w=1280)
    check(len(s._pace_open) == 1, "pacing opened on sustained oscillation")
    s.tick(t + 42 + 21)
    p = em.of('pacing')
    check(len(p) == 1 and p[0]['data']['reversals'] >= 6, f"pacing emitted after dog leaves ({p[0]['data'] if p else None})")
    # straight walk: no pacing
    s2, em2 = svc()
    for i in range(30):
        s2.on_detection('dog_0', 100 + i * 30, t + i, frame_w=1280)
    s2.tick(t + 30 + 30)
    check(not em2.of('pacing') and not s2._pace_open, "straight walk is not pacing")
    # kill switch
    s3, em3 = svc()
    s3.config['pacing_enabled'] = False
    ev = types.SimpleNamespace(subtype='dog_detected', data={'bbox': [0, 0, 100, 100], 'dog_id': 'd'}, timestamp=t)
    s3._on_vision(ev)
    check(not s3._pace_hist, "pacing_enabled=False ignores detections")


def test_treat_and_mission_and_status():
    s, em = svc()
    check(treat_source('coaching_reward') == 'auto' and treat_source('manual') == 'app'
          and treat_source('cloud_command') == 'app' and treat_source('connector_trick') == 'agent'
          and treat_source('connector') == 'connector' and treat_source('schedule') == 'schedule'
          and treat_source('mission') == 'schedule', "treat source mapping")
    ev = types.SimpleNamespace(subtype='treat_dispensed', timestamp=4000.0,
                               data={'reason': 'cloud_command', 'command_id': 'c-9', 'dog_id': 'aruco_1',
                                     'timestamp': 4000.0})
    s._on_reward(ev)
    tr = wait_for(em, 'treat')
    check(len(tr) == 1 and tr[0]['data']['source'] == 'app' and tr[0]['data']['command_id'] == 'c-9',
          "treat row carries source and command_id echo")
    check(em.of('status'), "status emitted on treat (treats_remaining change)")

    s._on_system(types.SimpleNamespace(subtype='mission.started', timestamp=5000.0,
                                       data={'mission_id': 7, 'mission_name': 'sit_stay', 'dog_id': 'aruco_1'}))
    s._on_system(types.SimpleNamespace(subtype='mission.completed', timestamp=5100.0,
                                       data={'mission_id': 7, 'mission_name': 'sit_stay', 'success': True, 'rewards_given': 2}))
    mr = em.of('mission_run')
    check(len(mr) == 1 and mr[0]['data']['result'] == 'success' and mr[0]['data']['mission_id'] == 'sit_stay'
          and mr[0]['data']['start'] and mr[0]['data']['end'], f"mission_run success ({mr[0]['data'] if mr else None})")
    s._on_system(types.SimpleNamespace(subtype='mission.completed', timestamp=5200.0,
                                       data={'mission_id': 8, 'mission_name': 'x', 'success': False}))
    s._on_system(types.SimpleNamespace(subtype='mission.stopped', timestamp=5300.0,
                                       data={'mission_id': 9, 'mission_name': 'y', 'reason': 'user'}))
    check([m['data']['result'] for m in em.of('mission_run')] == ['success', 'fail', 'aborted'],
          "mission_run result vocabulary success|fail|aborted")

    st = em.of('status')[-1]['data']
    check(set(st) >= {'battery', 'mode', 'treats_remaining', 'docked', 'light_level'}, "status fields per contract")

    d = s.mark_departure('aruco_1')
    a = s.mark_arrival('aruco_1')
    check(not em.of('departure') and not em.of('arrival') and d.get('ignored') and a.get('ignored'),
          "departure/arrival are retired (relay 2026-11-18): nothing emitted")


def test_stills():
    s, em = svc(stills=True)
    ev = types.SimpleNamespace(subtype='treat_dispensed', timestamp=7000.0,
                               data={'reason': 'manual', 'timestamp': 7000.0})
    s._on_reward(ev)
    check(not em.of('treat'), "treat emit deferred until the still is captured")
    tr = wait_for(em, 'treat')
    check(tr and tr[0]['data'].get('image_url') == 'https://relay/media/still.jpg', "treat carries image_url")
    # high severity episode gets a still, low does not
    t = 8000.0
    for i in range(12):
        s.on_bark({'loudness_db': -15}, t + i)
    s.tick(t + 12 + 31)
    eps = wait_for(em, 'bark_episode')
    check(eps and eps[0]['data']['severity'] == 'high' and eps[0]['data'].get('image_url'),
          "high-severity bark_episode carries image_url")
    s.on_bark({'loudness_db': -15}, t + 500)
    s.tick(t + 500 + 31)
    eps = wait_for(em, 'bark_episode', 2)
    check(len(eps) == 2 and eps[1]['data']['severity'] == 'low' and 'image_url' not in eps[1]['data'],
          "low-severity bark_episode has no still")
    # capture failure still emits
    s2, em2 = svc(stills=True)
    s2.capture_still_url = lambda: None
    s2._on_reward(ev)
    tr = wait_for(em2, 'treat')
    check(tr and 'image_url' not in tr[0]['data'], "treat still emitted when capture/upload fails")


def test_music():
    """Relay shape: music {action: start, track, trigger} when playback opens,
    music {action: stop, track, trigger, duration_s} when it closes."""
    s, em = svc()
    s.on_audio_state({'state': 'playing', 'playing': True, 'track': 'default/bach.mp3'}, 6000.0)
    m = em.of('music')
    check(len(m) == 1 and m[0]['data'] == {'action': 'start', 'track': 'bach.mp3', 'trigger': 'manual',
                                           'track_class': 'calming'},
          f"start row when playback opens: file name without its folder, trigger manual ({m[0]['data'] if m else None})")
    s.on_audio_state({'state': 'playing', 'playing': True, 'track': 'default/bach.mp3'}, 6010.0)
    check(len(em.of('music')) == 1, "a repeated playing event for the same track adds no row")
    s.on_audio_state({'state': 'stopped', 'playing': False}, 6120.0)
    m = em.of('music')
    check(len(m) == 2 and m[1]['data'] == {'action': 'stop', 'track': 'bach.mp3', 'trigger': 'manual',
                                           'duration_s': 120.0, 'track_class': 'calming'},
          f"stop row with duration_s when playback closes ({m[1]['data'] if len(m) > 1 else None})")
    s.on_audio_state({'state': 'stopped', 'playing': False}, 6130.0)
    check(len(em.of('music')) == 2, "a second stopped event adds no row")
    check(not any('start' in e['data'] or 'end' in e['data'] for e in m), "no old-shape {start, end} keys")

    # Silent Guardian's calming music -> trigger silent_guardian, kept on the stop row
    s, em = svc()
    _SG.calming_music_playing = True
    try:
        s.on_audio_state({'state': 'playing', 'playing': True, 'track': 'default/bach.mp3'}, 7000.0)
    finally:
        _SG.calming_music_playing = False
    s.on_audio_state({'state': 'stopped', 'playing': False}, 7045.5)
    m = em.of('music')
    check([e['data']['action'] for e in m] == ['start', 'stop']
          and all(e['data']['trigger'] == 'silent_guardian' for e in m) and m[1]['data']['duration_s'] == 45.5,
          f"SG music: one start + one stop, trigger silent_guardian ({[e['data'] for e in m]})")
    # ... also while SG is still inside play_file() (flag not yet set)
    s, em = svc()
    _SG.calming_track_starting = True
    try:
        s.on_audio_state({'state': 'playing', 'playing': True, 'track': 'default/bach.mp3'}, 7100.0)
    finally:
        _SG.calming_track_starting = False
    check(em.of('music')[0]['data']['trigger'] == 'silent_guardian', "trigger silent_guardian while the track is starting")

    # track change: stop for the old track, start for the new one
    s, em = svc()
    s.on_audio_state({'state': 'playing', 'playing': True, 'track': 'default/a.mp3'}, 8000.0)
    s.on_audio_state({'state': 'playing', 'playing': True, 'track': 'default/b.mp3'}, 8030.0)
    m = [(e['data']['action'], e['data']['track']) for e in em.of('music')]
    check(m == [('start', 'a.mp3'), ('stop', 'a.mp3'), ('start', 'b.mp3')], f"track change closes and reopens ({m})")

    # music_plan-owned playback: neither row (the trigger sends its own pair),
    # even when the session has already ended by the time the audio stops
    s, em = svc()
    owned = {'v': True}
    s._music_plan_session_active = lambda: owned['v']
    s.on_audio_state({'state': 'playing', 'playing': True, 'track': 'default/bach.mp3'}, 9000.0)
    owned['v'] = False
    s.on_audio_state({'state': 'stopped', 'playing': False}, 9060.0)
    check(not em.of('music'), f"plan-triggered music sends no start and no stop here ({em.of('music')})")

    # a file that maps to a registry sound_id ships that id
    import services.media.sound_registry as sr
    class _Reg:
        def id_for_path(self, p):
            return 'default/lullaby' if p.endswith('/songs/default/lullaby.mp3') else None
    real, sr.get_sound_registry = sr.get_sound_registry, lambda: _Reg()
    try:
        check(BehaviorEventService._wire_track('default/lullaby.mp3') == 'default/lullaby'
              and BehaviorEventService._wire_track('default/other.mp3') == 'other.mp3',
              "track = sound_id when the file maps to one, else the file name")
    finally:
        sr.get_sound_registry = real


def test_intervention_logged_once():
    """R2: Silent Guardian's _start_intervention publishes sg_intervention_record
    {triggered} and then sg_escalation. That is ONE intervention."""
    s, em = svc()
    t = 12000.0
    s.on_sg_intervention_record({'phase': 'triggered', 'escalation_level': 4, 'dog_id': 'd1'}, t)
    s.on_sg_escalation({'escalation_level': 4, 'dog_id': 'd1', 'dog_name': 'Elsa'}, t + 0.01)
    check(not em.of('intervention'), "the escalation event right after 'triggered' closes nothing")
    s.on_sg_intervention_record({'phase': 'outcome', 'escalation_level': 4, 'quiet_achieved': True,
                                 'treat_given': True, 'music_played': True, 'dog_id': 'd1'}, t + 80)
    iv = em.of('intervention')
    check(len(iv) == 1, f"one _start_intervention + one outcome -> exactly one intervention row ({len(iv)})")
    d = iv[0]['data'] if iv else {}
    check(d.get('result') == 'quiet' and d.get('sg_level') == 4 and d.get('kind') == 'treat'
          and d.get('music_played') is True and d.get('treat_given') is True and iv[0]['kw'].get('dog_name') == 'Elsa',
          f"L4 success with a treat still says music was used ({d})")
    # an EARLIER intervention left open is still closed as no_quiet
    s.on_sg_intervention_record({'phase': 'triggered', 'escalation_level': 1, 'dog_id': 'd1'}, t + 200)
    s.on_sg_escalation({'escalation_level': 1, 'dog_id': 'd1'}, t + 200)
    s.on_sg_intervention_record({'phase': 'triggered', 'escalation_level': 2, 'dog_id': 'd1'}, t + 400)
    s.on_sg_escalation({'escalation_level': 2, 'dog_id': 'd1'}, t + 400)
    iv = em.of('intervention')
    check(len(iv) == 2 and iv[1]['data']['result'] == 'no_quiet' and iv[1]['data']['sg_level'] == 1,
          f"an earlier open intervention closes as no_quiet when the next one starts ({[e['data'] for e in iv[1:]]})")
    # another dog inside 2 s is another intervention
    s.on_sg_escalation({'escalation_level': 2, 'dog_id': 'd2'}, t + 401)
    check(len(em.of('intervention')) == 3, "a start for another dog is not merged")
    # R3: level 4 where no track started is not 'music'
    s2, em2 = svc()
    s2.on_sg_intervention_record({'phase': 'triggered', 'escalation_level': 4}, t)
    s2.on_sg_escalation({'escalation_level': 4}, t)
    s2.on_sg_intervention_record({'phase': 'outcome', 'escalation_level': 4, 'quiet_achieved': False,
                                  'music_played': False}, t + 90)
    d = em2.of('intervention')[0]['data']
    check(d['kind'] == 'voice' and d['music_played'] is False and d['treat_given'] is False,
          f"L4 with no track started: kind is not music ({d})")


def test_mode_change_segments():
    """ROBOT-STATE v2 E1: one mode_change on every change of state.mode; mode =
    one of the five, ts = the switch, dog_id null, data carries session_dog_id /
    source / reason / command_id / previous_duration_s."""
    s, em = svc()
    s._mode_seg = {'mode': 'idle', 'start': 1000.0}
    s._on_mode_change({'previous_mode': 'idle', 'new_mode': 'silent_guardian', 'mode': 'silent_guardian',
                       'reason': 'User override', 'contract_reason': 'dropdown', 'source': 'connector',
                       'command_id': 'c-9', 'session_dog_id': 'ELSA', 'timestamp': 1060.0})
    mc = em.of('mode_change')
    check(len(mc) == 1 and mc[0]['data'] == {'mode': 'silent_guardian', 'previous_mode': 'idle',
                                             'session_dog_id': 'ELSA', 'source': 'connector',
                                             'reason': 'dropdown', 'command_id': 'c-9',
                                             'previous_duration_s': 60.0}
          and mc[0]['kw'].get('ts') == 1060.0,
          f"switch -> mode_change with exactly the E1 data keys ({mc[0]['data'] if mc else None})")
    check(mc[0]['kw'].get('resolve_dog') is False and not mc[0]['kw'].get('dog_id'),
          "mode_change: dog_id null always")
    s._on_mode_change({'previous_mode': 'silent_guardian', 'new_mode': 'coach', 'mode': 'coach', 'timestamp': 1100.0})
    s._on_mode_change({'previous_mode': 'coach', 'new_mode': 'idle', 'mode': 'idle', 'timestamp': 1400.0})
    mc = em.of('mode_change')
    check([r['data']['mode'] for r in mc] == ['silent_guardian', 'coach', 'idle']
          and [r['kw']['ts'] for r in mc] == [1060.0, 1100.0, 1400.0]
          and [r['data']['previous_duration_s'] for r in mc] == [60.0, 40.0, 300.0]
          and mc[2]['data']['source'] == 'robot' and mc[2]['data']['command_id'] is None,
          "every switch is sent, in order, each at its own time; default source robot")
    s._on_mode_change({'previous_mode': 'idle', 'new_mode': 'idle', 'mode': 'idle', 'timestamp': 1410.0})
    check(len(em.of('mode_change')) == 3, "a repeat of the same mode sends nothing")
    # R6: internal modes outside the five are "idle" -> nothing from idle
    for internal in ('night_sentry', 'photography', 'emergency', 'shutdown'):
        s._on_mode_change({'previous_mode': 'idle', 'new_mode': internal, 'mode': 'idle', 'timestamp': 1420.0})
    check(len(em.of('mode_change')) == 3, "idle -> night_sentry/photography/emergency/shutdown emits nothing (R6)")
    check(s._close_mode_segment(1450.0, next_mode='shutdown', reason='service_stop') is None
          and len(em.of('mode_change')) == 3, "service stop while idle sends nothing")
    s._mode_seg = {'mode': 'silent_guardian', 'start': 2000.0}
    s._on_mode_change({'previous_mode': 'silent_guardian', 'new_mode': 'night_sentry', 'mode': 'idle', 'timestamp': 2010.0})
    mc = em.of('mode_change')
    check(len(mc) == 4 and mc[3]['data']['mode'] == 'idle' and mc[3]['data']['previous_mode'] == 'silent_guardian',
          "silent_guardian -> night_sentry is reported as the change to idle")
    s._mode_seg = {'mode': 'coach', 'start': 3000.0}
    s._close_mode_segment(3013.0, next_mode='shutdown', reason='service_stop')
    mc = em.of('mode_change')
    check(len(mc) == 5 and mc[4]['data']['mode'] == 'idle' and mc[4]['data']['reason'] == 'service_stop'
          and all(r['data']['mode'] in ('idle', 'silent_guardian', 'coach', 'mission', 'manual') for r in mc),
          "service stop in a session mode -> change to idle; only the five values are ever sent")

    # outbox: mode_change ships dog_id null; a pre-2026-11-18 stay row ships at the stay's START
    from services.cloud.relay_client import RelayClient
    w = RelayClient._wire_event({'event_id': 'e1', 'type': 'mode_change', 'ts': '2026-11-18T10:00:00Z',
                                 'data': {'mode': 'silent_guardian'}, 'device_id': 'tb'})
    check(w is not None and 'dog_id' in w and w['dog_id'] is None and w['data']['mode'] == 'silent_guardian',
          "outbox ships mode_change with dog_id null")
    w = RelayClient._wire_event({'event_id': 'e4', 'type': 'treat', 'ts': 'x', 'dog_id': None,
                                 'id_method': 'none', 'data': {}})
    check(w is not None and w['dog_id'] is None and w['data']['id_method'] == 'none',
          "A6: an unattributed row ships with dog_id null, id_method none")
    w = RelayClient._wire_event({'event_id': 'e2', 'type': 'mode_change', 'ts': '2026-11-17T22:30:00Z',
                                 'data': {'mode': 'silent_guardian', 'start': '2026-11-17T21:00:00Z',
                                          'end': '2026-11-17T22:30:00Z', 'duration_s': 5400.0, 'next_mode': 'idle'}})
    check(w is not None and w['ts'] == '2026-11-17T21:00:00Z' and w['duration_s'] == 5400.0,
          "held stay row from an older build -> sent as 'entered mode at start'")
    check(RelayClient._wire_event({'event_id': 'e3', 'type': 'treat', 'ts': 'x', 'data': {}}) is None,
          "dog-scoped types without a dog are still held")


def test_trick_attempt_and_coach_session():
    """Relay 2026-11-08: trick_attempt per cue (coach / mission / run_trick) and
    coach_session {start, end, cues_given, successes, treats} per Coach activation."""
    import types as _types
    s, em = svc()

    def sysev(subtype, data, ts):
        return _types.SimpleNamespace(subtype=subtype, data=data, timestamp=ts, source='t')

    def rewev(data, ts):
        return _types.SimpleNamespace(subtype='treat_dispensed', data=data, timestamp=ts, source='t')

    # A run_trick-only COACH activation (engine held, one agent cue) -> no coach_session row
    s._on_system(sysev('coaching_started', {}, 2000.0))
    s._on_system(sysev('trick_attempt', {'source': 'run_trick', 'cue': 'sit', 'result': 'success',
                                         'confidence': 0.91, 'dog_id': 'aruco_1', 'attempt': 1,
                                         'behavior': 'sit', 'time': 2010.0}, 2010.0))
    s._on_system(sysev('coaching_stopped', {}, 2020.0))
    ta = em.of('trick_attempt')
    check(len(ta) == 1 and ta[0]['data']['source'] == 'run_trick' and ta[0]['data']['cue'] == 'sit'
          and ta[0]['data']['result'] == 'success' and ta[0]['data']['confidence'] == 0.91
          and ta[0]['data']['attempt'] == 1 and ta[0]['kw'].get('dog_id') == 'aruco_1',
          f"run_trick cue -> trick_attempt {{cue, result, confidence, source, attempt}} ({ta[0]['data'] if ta else None})")
    check(ta[0]['data']['time'] == _iso(2010.0), "trick_attempt.time is the producer's cue-resolution time")
    check(len(em.of('coach_session')) == 0, "COACH entered only for run_trick (no coach cues) -> no coach_session row")

    # A real Coach activation: 3 cues, 2 successes, 2 coaching treats; an app treat inside is not counted
    s._on_system(sysev('coaching_started', {}, 3000.0))
    s._on_system(sysev('trick_attempt', {'source': 'coach', 'cue': 'sit', 'result': 'timeout',
                                         'confidence': None, 'dog_id': 'aruco_1', 'attempt': 1,
                                         'time': 3030.0}, 3030.0))
    s._on_system(sysev('trick_attempt', {'source': 'coach', 'cue': 'sit', 'result': 'success',
                                         'confidence': 0.8, 'dog_id': 'aruco_1', 'attempt': 2,
                                         'behavior': 'sit', 'time': 3050.0}, 3050.0))
    s._on_reward(rewev({'reason': 'coaching_reward', 'dog_id': 'aruco_1', 'timestamp': 3052.0}, 3052.0))
    s._on_reward(rewev({'reason': 'manual', 'dog_id': 'aruco_1', 'timestamp': 3060.0}, 3060.0))
    s._on_system(sysev('trick_attempt', {'source': 'coach', 'cue': 'speak', 'result': 'success',
                                         'confidence': 1.0, 'dog_id': 'aruco_1', 'attempt': 1,
                                         'behavior': 'bark', 'time': 3400.0}, 3400.0))
    s._on_reward(rewev({'reason': 'coaching_reward', 'dog_id': 'aruco_1', 'timestamp': 3402.0}, 3402.0))
    # a mission cue arriving mid-activation counts as its own trick_attempt, not a coach cue
    s._on_system(sysev('trick_attempt', {'source': 'mission', 'cue': 'laydown', 'result': 'no_dog',
                                         'dog_id': 'aruco_1', 'attempt': 1, 'time': 3500.0}, 3500.0))
    check(len(em.of('coach_session')) == 0, "coach_session is not sent before the activation ends")
    s._on_system(sysev('coaching_stopped', {}, 3600.0))
    cs = em.of('coach_session')
    check(len(cs) == 1 and cs[0]['data']['end'] == _iso(3600.0)
          and cs[0]['data']['cues'] == 3 and cs[0]['data']['successes'] == 2
          and cs[0]['data']['treats'] == 2 and cs[0]['data']['duration_s'] == 600.0
          and cs[0]['data']['tricks'] == ['sit', 'speak'] and cs[0]['data']['end_reason'] == 'app',
          f"coach_session {{cues 3, successes 2, tricks, end_reason, duration_s 600}} ({cs[0]['data'] if cs else None})")
    check(cs[0]['kw'].get('dog_id') == 'dog-elsa' and cs[0]['kw'].get('resolve_dog') is False
          and cs[0]['kw'].get('id_method') == 'session',
          "coach_session dog_id is the session dog (session_dog_id), sent as is")
    check(cs[0]['kw'].get('ts') == 3000.0, "coach_session ts is the session START")
    sid = cs[0]['kw'].get('event_id')
    coach_rows = [t for t in em.of('trick_attempt') if t['data']['source'] == 'coach']
    check(bool(sid) and len(coach_rows) == 3 and all(t['data'].get('session_id') == sid for t in coach_rows),
          "every Coach cue of the session carries data.session_id = the coach_session event_id")
    check(all('session_id' not in t['data'] for t in em.of('trick_attempt') if t['data']['source'] != 'coach'),
          "run_trick / mission cues carry no session_id")
    check(len(em.of('trick_attempt')) == 5 and em.of('trick_attempt')[-1]['data']['result'] == 'no_dog'
          and em.of('trick_attempt')[-1]['data']['source'] == 'mission',
          "mission cue -> trick_attempt source=mission result=no_dog")

    # Empty activation (dog never came): still a row with zero counts
    s._on_system(sysev('coaching_started', {}, 4000.0))
    s._on_system(sysev('coaching_stopped', {}, 4100.0))
    cs = em.of('coach_session')
    check(len(cs) == 2 and cs[1]['data']['cues'] == 0 and cs[1]['data']['treats'] == 0
          and cs[1]['data']['duration_s'] == 100.0 and cs[1]['kw']['event_id'] != sid,
          "Coach session with no cues at all -> coach_session row with zero counts, its own event_id")

    # Unknown result string is clamped to the contract set
    s._on_system(sysev('trick_attempt', {'source': 'coach', 'cue': 'sit', 'result': 'weird', 'time': 4200.0}, 4200.0))
    check(em.of('trick_attempt')[-1]['data']['result'] == 'timeout', "off-contract result clamps to 'timeout'")

    # Open activation closed on service stop
    s._on_system(sysev('coaching_started', {}, 5000.0))
    s._running = True
    s.stop()
    check(len(em.of('coach_session')) == 3 and em.of('coach_session')[-1]['data']['end_reason'] == 'shutdown',
          "service stop closes the open coach session (end_reason shutdown)")
    check(not os.path.exists(s._coach_open_path()), "a closed session leaves no session file")

    # No session dog: the row still ships, dog null + id_method none (not held)
    s._on_system(sysev('coaching_started', {}, 5500.0))
    s.read_session_dog = lambda: None
    s._on_system(sysev('coaching_started', {}, 5600.0))      # restart without a stop closes the first
    s._on_system(sysev('coaching_stopped', {}, 5700.0))
    cs = em.of('coach_session')
    check(len(cs) == 5 and cs[3]['kw']['dog_id'] == 'dog-elsa' and cs[4]['kw']['dog_id'] is None
          and cs[4]['kw']['id_method'] == 'none',
          "Coach with no session dog -> coach_session dog_id null, id_method none")

    # Crash / power loss with Coach open: the next start sends that session, same event_id
    s2, em2 = svc()
    s2._on_system(sysev('coaching_started', {}, 6000.0))
    s2._on_system(sysev('trick_attempt', {'source': 'coach', 'cue': 'spin', 'result': 'success',
                                          'time': 6040.0}, 6040.0))
    open_id = em2.of('trick_attempt')[0]['data']['session_id']
    s2.tick(6100.0)                                            # last "still running" stamp
    check(os.path.exists(s2._coach_open_path()), "an open session is kept on disk")
    s3, em3 = svc()
    s3.config['coach_open_file'] = s2._coach_open_path()       # the process that comes up after the crash
    s3._recover_coach_session()
    cs = em3.of('coach_session')
    check(len(cs) == 1 and cs[0]['kw']['event_id'] == open_id and cs[0]['kw']['ts'] == 6000.0
          and cs[0]['data']['duration_s'] == 100.0 and cs[0]['data']['cues'] == 1
          and cs[0]['data']['successes'] == 1 and cs[0]['data']['end_reason'] == 'reboot'
          and cs[0]['kw']['dog_id'] == 'dog-elsa',
          f"session left open by a crash is sent at the next start with the same event_id ({cs[0] if cs else None})")
    s3._recover_coach_session()
    check(len(em3.of('coach_session')) == 1, "recovery sends it once")


if __name__ == '__main__':
    test_bark_episode()
    test_intervention_and_settle()
    test_intervention_logged_once()
    test_pacing()
    test_treat_and_mission_and_status()
    test_stills()
    test_music()
    test_mode_change_segments()
    test_trick_attempt_and_coach_session()
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILURE(S): {FAILS}")
    sys.exit(1 if FAILS else 0)
