#!/usr/bin/env python3
"""Dog Identity v1: evidence stills, scan, name call, sound slots
(contract C4, C7, C9 as amended 2026-12-01; brief R1, R3, R5, R6).

Standalone, no hardware, no relay (takes ~6 s: the stills are timed for real):
    python3 tests/cloud/test_dog_identity_evidence_scan.py
"""
import json, os, sys, tempfile, threading, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np

import core.dog_identity as di
import core.state as state_mod
import services.media.treat_evidence as te
import services.perception.dog_scan as ds
from services.cloud.tool_dispatcher import ToolDispatcher
from services.media.sound_registry import SoundRegistry

ELSA = '019f58ad-03c9-7aff-adae-b697fb058ffc'

# Never build the real gimbal / night-mode / relay services from a test.
te.gimbal_offsets = lambda: (12.5, -3.0)
te.ir_mode = lambda: False
ds.ir_mode = lambda: False
te.relay_client = lambda: None
ds.relay_client = lambda: None


class FakeDetector:
    """A camera producing a 1280x720 frame every 100 ms, one dog box."""
    def __init__(self, boxes=None, fresh=True):
        self.boxes = boxes if boxes is not None else [{'x': 0.4, 'y': 0.3, 'w': 0.2, 'h': 0.4, 'conf': 0.83}]
        self.fresh = fresh
        self.requests = 0

    def get_last_frame_with_timestamp(self):
        now = time.time()
        return np.full((720, 1280, 3), 90, np.uint8), now - (now % 0.1)

    def get_latest_detections(self, max_age_s=0.3):
        return [dict(b) for b in self.boxes] if self.fresh else None

    def request_detection(self, timeout_s=1.5):
        self.requests += 1
        return {'frame': np.full((720, 1280, 3), 90, np.uint8), 'boxes': [dict(b) for b in self.boxes],
                'time': time.time()}


class FakeDispenser:
    is_dispensing = True
    dispense_started_mono = 0.0
    _beam_listener = None
    _evidence_lookup = None


class FakeRelay:
    def __init__(self, connected=True):
        self._connected = connected
        self.uploads, self.frames = [], []

    def upload_media_sync(self, filepath, content_type='image/jpeg', timeout=20.0, filename=None, data=None):
        blob = data if data is not None else open(filepath, 'rb').read()
        self.uploads.append((filename, len(blob), filepath))
        return f"https://relay.test/api/media/download/wimz_robot_05_{filename}"

    def send_message(self, frame):
        self.frames.append(frame)


def jpeg_size(blob):
    import cv2
    img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    return img.shape[1], img.shape[0]


def test_a1_three_stills_on_time_with_metadata_then_sent_oldest_first():
    tmp = Path(tempfile.mkdtemp())
    disp, det = FakeDispenser(), FakeDetector()
    svc = te.TreatEvidenceService(directory=tmp, detector=det, dispenser=disp)
    svc._running = True
    tmp.mkdir(exist_ok=True)
    disp.dispense_started_mono = 111.0
    t0 = time.monotonic()
    svc.on_beam(t0)
    svc.on_beam(t0 + 0.05)                       # second treat of the same dispense: ignored
    assert svc._q.qsize() == 1
    eid = svc.evidence_id_for(111.0)
    assert eid and svc.evidence_id_for(222.0) is None
    _t0, _eid = svc._q.get()
    svc._capture_treat(_t0, _eid)                # blocks ~5 s
    rows = svc.unsent()
    assert [r[0] for r in rows] == [f"{eid}_0", f"{eid}_1", f"{eid}_2"]
    for (stem, doc), want in zip(rows, (0, 2000, 5000)):
        m = doc['meta']
        assert m['kind'] == 'treat_evidence' and m['evidence_id'] == eid
        assert abs(m['offset_ms'] - want) <= 150, (stem, m['offset_ms'])
        assert set(m) == {'kind', 'evidence_id', 'index', 'offset_ms', 'light_level', 'ir_mode',
                          'pan_deg', 'tilt_deg', 'detections'}
        assert m['detections'] == det.boxes and m['light_level'] == 35      # 90 of 255 on the 0-100 scale
        assert (m['pan_deg'], m['tilt_deg'], m['ir_mode']) == (12.5, -3.0, False)
        assert jpeg_size((tmp / f"{stem}.jpg").read_bytes()) == (1024, 576)      # long edge 1024
    # relay down: nothing leaves, everything stays queued
    down = FakeRelay(connected=False)
    assert svc.send_next(rc=down) is False and down.uploads == [] and len(svc.unsent()) == 3
    # relay back: oldest first, upload then one top-level frame with image_url + metadata
    rc = FakeRelay()
    assert [svc.send_next(rc=rc) for _ in range(4)] == [True, True, True, None]
    assert [f['index'] for f in rc.frames] == [0, 1, 2]
    f = rc.frames[0]
    assert f['type'] == 'photo_upload' and f['evidence_id'] == eid
    assert f['image_url'] == f"/api/media/download/wimz_robot_05_{eid}_0.jpg"      # relative, never absolute
    assert te.relay_media_path('/api/media/download/a.jpg') == '/api/media/download/a.jpg'
    assert svc.unsent() == []
    # not acked: due again after ACK_WAIT_S, 3 attempts in all; an ack ends it
    late = time.time() + te.ACK_WAIT_S + 1
    assert [r[0] for r in svc.unsent(now=late)] == [f"{eid}_0", f"{eid}_1", f"{eid}_2"]
    svc.on_ack({'type': 'photo_upload_ack', 'kind': 'treat_evidence', 'evidence_id': eid, 'index': 0,
                'ok': True, 'photo_id': 'p-1', 'duplicate': False})
    svc.on_ack({'type': 'photo_upload_ack', 'kind': 'treat_evidence', 'evidence_id': eid, 'index': 1,
                'ok': False, 'photo_id': None, 'duplicate': False, 'error': 'bad_image'})
    assert [r[0] for r in svc.unsent(now=late)] == [f"{eid}_2"]
    doc = json.loads((tmp / f"{eid}_2.json").read_text()); doc['attempts'] = te.MAX_SEND_ATTEMPTS
    (tmp / f"{eid}_2.json").write_text(json.dumps(doc))
    assert svc.unsent(now=late) == []


def test_stale_detections_send_an_empty_list_and_old_stills_are_not_sent():
    tmp = Path(tempfile.mkdtemp())
    svc = te.TreatEvidenceService(directory=tmp, detector=FakeDetector(fresh=False), dispenser=FakeDispenser())
    svc._capture_one(time.monotonic(), 'ev-x', 0, 0.0)
    doc = json.loads((tmp / 'ev-x_0.json').read_text())
    assert doc['meta']['detections'] == []
    doc['captured_at'] = time.time() - 25 * 3600                  # older than 24 h
    (tmp / 'ev-x_0.json').write_text(json.dumps(doc))
    assert svc.unsent() == [] and svc.send_next(rc=FakeRelay()) is None
    old = time.time() - 8 * 86400
    os.utime(tmp / 'ev-x_0.jpg', (old, old)); os.utime(tmp / 'ev-x_0.json', (old, old))
    assert svc.prune() == 2 and list(tmp.iterdir()) == []         # deleted after 7 days


def test_a4_no_dispense_or_flag_off_means_no_evidence():
    disp = FakeDispenser(); disp.is_dispensing = False
    svc = te.TreatEvidenceService(directory=Path(tempfile.mkdtemp()), detector=FakeDetector(), dispenser=disp)
    svc.on_beam(time.monotonic())                # stray beam break outside a dispense
    assert svc._q.empty()
    di._enabled_override = False
    te._service = None
    assert te.start_if_enabled() is None and te._service is None


class FakeGimbal:
    """tb5's numbers; records where the sweep went."""
    pan_units_per_degree = 1.405

    def __init__(self):
        from services.motion.pan_tilt import PanTiltService
        self.pt = pt = PanTiltService.__new__(PanTiltService)
        pt.servo_initialized, pt.servo = True, object()
        pt._last_manual_move, pt._look_lock = 0.0, threading.Lock()
        pt._manual_camera_control = False
        pt.pan_limits, pt.tilt_limits = (-108, 262), (29, 290)
        pt.center_pan, pt.center_tilt, pt._tilt_down_sign = 46, 90, -1.0
        pt.current_pan, pt.current_tilt = 60, 110               # P0, T0: off-centre
        pt.pan_units_per_degree = 1.405
        pt.SCAN_SPEED_DPS = 1e9
        self.moves = []

        def _move(pan, tilt, force=False):
            pt.current_pan, pt.current_tilt = pan, tilt
            self.moves.append((round(pan, 1), tilt))
        pt._move_to_position = _move


def test_c1_c2_scan_sweeps_left_to_right_returns_home_and_sends_only_crops():
    ds._last_scan_start = 0.0
    g, det, rc = FakeGimbal(), FakeDetector(), FakeRelay()
    assert [round(p, 1) for p in g.pt.scan_positions(45)] == [262.0, 198.8, 135.6, 72.3, 9.1, -54.1, -108.0]
    t = time.monotonic()
    out = ds.run_scan(t, ELSA, 'c-1', pantilt=g.pt, detector=det, rc=rc)
    assert out['ok'] and out['partial'] is False and out['positions'] == 7 and det.requests == 7
    assert (g.pt.current_pan, g.pt.current_tilt) == (60, 110)                 # back at P0, T0
    assert g.pt._manual_camera_control is False and not g.pt._look_lock.locked()
    assert all(tilt == 90 for _p, tilt in g.moves[:-1])                       # tilt 0 during the sweep
    d = out['detections']
    assert [x['n'] for x in d] == list(range(1, 8)) and [x['frame_index'] for x in d] == list(range(7))
    assert d[0]['pan_deg'] == -216.0 and d[-1]['pan_deg'] == 154.0            # look convention, servo units
    assert d[0]['offset_deg'] == 0.0 and d[0]['box_h_frac'] == 0.4 and d[0]['conf'] == 0.83
    assert set(d[0]) == {'n', 'frame_index', 'pan_deg', 'tilt_deg', 'offset_deg', 'box_h_frac', 'conf'}
    assert len(rc.frames) == 7 and [f['index'] for f in rc.frames] == list(range(1, 8))
    f = rc.frames[0]
    assert f['type'] == 'photo_upload' and f['kind'] == 'scan_crop' and f['scan_id'] == out['scan_id']
    assert f['image_url'].startswith('/api/media/download/wimz_robot_05_')
    assert all(path is None for _n, _s, path in rc.uploads)                   # crops go from memory, never disk
    # crop = box + 25 % each side: 0.2*1.5*1280 x 0.4*1.5*720 = 384 x 432 (under 512: not upscaled)
    crop = ds.crop_box(np.zeros((720, 1280, 3), np.uint8), det.boxes[0])
    assert (crop.shape[1], crop.shape[0]) == (384, 432)
    big = ds.crop_box(np.zeros((720, 1280, 3), np.uint8), {'x': 0.0, 'y': 0.0, 'w': 1.0, 'h': 1.0})
    assert jpeg_size(te.encode_jpeg(big, ds.SCAN_CROP_LONG_EDGE_PX)) == (512, 288)
    # empty room
    ds._last_scan_start = 0.0
    rc2 = FakeRelay()
    out2 = ds.run_scan(time.monotonic(), ELSA, 'c-2', pantilt=g.pt, detector=FakeDetector(boxes=[]), rc=rc2)
    assert out2['ok'] and out2['detections'] == [] and rc2.frames == [] and rc2.uploads == []


def test_no_attribute_set_in_init_hides_a_method():
    """tb5, 2026-12-24: __init__ set self.scan_positions (a list), which hid
    the scan_positions() method: every scan_for_dogs failed with "'list'
    object is not callable". The fakes here skip __init__, so check the source."""
    import inspect
    import re
    from services.motion.pan_tilt import PanTiltService
    assigned = set(re.findall(r'self\.(\w+)\s*=[^=]', inspect.getsource(PanTiltService.__init__)))
    methods = {n for n, v in vars(PanTiltService).items() if callable(v)}
    assert not (assigned & methods), f"__init__ overwrites methods: {assigned & methods}"


def test_a_scan_that_raises_does_not_start_the_30_s_clock():
    ds._last_scan_start = 0.0
    g, det, rc = FakeGimbal(), FakeDetector(), FakeRelay()

    def boom(*a, **kw):
        raise TypeError("'list' object is not callable")
    g.pt.scan_sweep = boom
    try:
        ds.run_scan(time.monotonic(), ELSA, 'c-x', pantilt=g.pt, detector=det, rc=rc)
        raise AssertionError('run_scan swallowed the exception')
    except TypeError:
        pass
    assert ds._last_scan_start == 0.0 and not ds.rate_limited()


def test_scan_caps_at_12_and_stops_at_the_time_limit_but_still_returns_home():
    found = [{'frame_index': i % 7, 'x': (i * 37 % 100) / 100, 'conf': round(0.4 + i * 0.01, 2)} for i in range(20)]
    kept = ds.order_and_number(found)
    assert len(kept) == 12 and min(k['conf'] for k in kept) == 0.48
    assert [(k['frame_index'], k['x']) for k in kept] == sorted((k['frame_index'], k['x']) for k in kept)
    ds._last_scan_start = 0.0
    g = FakeGimbal()
    out = ds.run_scan(time.monotonic() - 16.0, ELSA, 'c-3', pantilt=g.pt, detector=FakeDetector(), rc=FakeRelay())
    assert out['ok'] and out['partial'] is True and out['positions'] == 0
    assert (g.pt.current_pan, g.pt.current_tilt) == (60, 110)


class ModeState:
    def __init__(self, mode):
        self.mode = mode

    def get_contract_mode(self):
        return self.mode


def test_c3_c4_r6_scan_refusals_in_order():
    d = ToolDispatcher()
    di._enabled_override = False
    assert d._tool_scan_for_dogs({'dog_id': ELSA}, None)['error']['code'] == 'feature_disabled'
    assert d._tool_name_call({'dog_id': ELSA}, None)['error']['code'] == 'feature_disabled'
    di._enabled_override = True
    state_mod.get_state = lambda: ModeState('coach')
    ds._last_scan_start = time.monotonic() - 10.0
    assert d._tool_scan_for_dogs({'dog_id': ELSA}, None)['error']['code'] == 'rate_limited'   # before mode_busy
    ds._last_scan_start = 0.0
    for mode in ('coach', 'mission', 'manual'):
        state_mod.get_state = lambda m=mode: ModeState(m)
        assert d._tool_scan_for_dogs({'dog_id': ELSA}, None)['error']['code'] == 'mode_busy'
    assert ds._last_scan_start == 0.0                         # a refused scan starts no 30 s clock


def test_e1_e2_name_call_slot_and_fallback():
    root = Path(tempfile.mkdtemp())
    reg = SoundRegistry(factory_roots={'default': root / 'factory'}, override_root=root / '_custom',
                        slot_root=root / '_slots')
    sid = f"name_call_{ELSA}"
    assert reg.resolve(sid) is None and not reg.has_override(sid)
    assert reg.replace(sid, b'ID3fake-mp3', 'mp3')['success']
    assert reg.resolve(sid) == str(root / '_slots' / f"{sid}.mp3") and reg.has_override(sid)
    assert reg.reset_all()['success'] and reg.resolve(sid)    # factory reset keeps the name call
    assert reg.replace('name_call_../../x', b'x', 'mp3')['success'] is False     # no path tricks
    assert reg.replace('not_a_slot', b'x', 'mp3')['success'] is False

    import services.media.sound_registry as sr
    import services.media.usb_audio as ua
    import services.cloud.event_emitter as ee
    played, events = [], []

    class Audio:
        def play_file(self, path):
            played.append(path)
            return {'success': True}

    class Emitter:
        def emit(self, etype, data, **kw):
            events.append((etype, data, kw))
    sr.get_sound_registry = lambda: reg
    ua.get_usb_audio_service = lambda: Audio()
    ee.get_event_emitter = lambda: Emitter()
    di._enabled_override = True
    d = ToolDispatcher()
    out = d._tool_name_call({'dog_id': ELSA, 'dog_name': 'Elsa', 'fallback_url': 'https://x/e.mp3',
                             '_command_id': 'c-9'}, None)
    assert out == {'ok': True, 'played': True, 'voice': 'owner_recording'} and played == [reg.resolve(sid)]
    assert events == [('name_call', {'voice': 'owner_recording', 'source': 'connector', 'command_id': 'c-9'},
                       {'dog_id': ELSA, 'id_method': 'explicit', 'resolve_dog': False})]
    urls = []
    d._tool_play_sound = lambda args, cancel: (urls.append(args) or {'ok': True})
    out = d._tool_name_call({'dog_id': 'other-dog', 'dog_name': 'Bezik', 'fallback_url': 'https://x/b.mp3'}, None)
    assert out == {'ok': True, 'played': True, 'voice': 'wimz_voice'}
    assert urls == [{'url': 'https://x/b.mp3', 'kind': 'tts'}] and events[-1][1]['voice'] == 'wimz_voice'
    assert d._tool_name_call({'dog_id': 'third-dog'}, None)['ok'] is False        # no recording, no fallback


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print(f"PASS {name}")
    print("\nALL PASS")
