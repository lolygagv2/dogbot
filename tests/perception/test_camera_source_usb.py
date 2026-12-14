"""camera.source / camera.gimbal profile keys (2026-12-10, treatbot2 OBSBOT rebuild).

No hardware: a fake config with none of the ten new keys must take the CSI
camera + PCA9685 servo path exactly as before; the USB camera's lores
geometry and the OBSBOT angle mapping are checked with fake frames / a fake
writer.

Run: /home/morgan/dogbot/env_new/bin/python -m pytest tests/perception/test_camera_source_usb.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.config_loader import CameraConfig  # noqa: E402

NEW_KEYS = ('source', 'usb_match', 'usb_width', 'usb_height', 'usb_fps', 'usb_fourcc',
            'usb_rotation', 'gimbal', 'obsbot_pan_sign', 'obsbot_tilt_sign')

# A profile camera section as treatbot1/3/4/5 have it today (none of the new keys).
OLD_CAMERA = {'pan_center': 134, 'tilt_center': 90, 'pan_min': -10, 'pan_max': 270,
              'tilt_min': 45, 'tilt_max': 250, 'rotation': 180}


class FakeConfig:
    def __init__(self, camera):
        self.camera = CameraConfig(camera)
        self.raw = {'camera': camera}


def test_defaults_equal_todays_behaviour():
    assert not any(k in OLD_CAMERA for k in NEW_KEYS)
    cam = FakeConfig(OLD_CAMERA).camera
    assert cam.source == 'csi'
    assert cam.gimbal == 'servo'
    assert cam.usb_match == ''
    assert (cam.usb_width, cam.usb_height, cam.usb_fps, cam.usb_fourcc) == (1280, 720, 30, 'MJPG')
    assert cam.usb_rotation == 0
    assert (cam.obsbot_pan_sign, cam.obsbot_tilt_sign) == (1, 1)
    assert cam.effective_rotation == 180          # CSI rotation still used


def test_usb_rotation_replaces_rotation_only_for_usb():
    cam = FakeConfig(dict(OLD_CAMERA, source='usb', usb_rotation=90)).camera
    assert cam.effective_rotation == 90


def test_csi_path_is_taken_without_new_keys(monkeypatch):
    from core.vision import usb_camera
    import services.perception.camera_detect as cd
    from core.hardware.obsbot_gimbal import build_gimbal
    fake = FakeConfig(OLD_CAMERA)
    assert usb_camera.usb_camera_selected(fake) is False
    assert build_gimbal(fake, 134, 90) is None    # None -> PanTiltService uses the PCA9685 ServoController
    monkeypatch.setattr(usb_camera, 'usb_camera_selected', lambda config=None: False)
    assert cd._usb_selected() is False
    # detect_camera_model must go to Picamera2, not report the USB model
    monkeypatch.setattr(cd, '_usb_selected', lambda: False)
    assert cd.detect_camera_model() != cd.USB_CAMERA_MODEL


def test_detector_initialize_camera_takes_csi_path(monkeypatch):
    import config.config_loader as cl
    import services.perception.detector as det_mod
    fake = FakeConfig(OLD_CAMERA)
    monkeypatch.setattr(cl, 'get_config', lambda: fake)
    monkeypatch.setattr(det_mod, 'get_config', lambda: fake)
    calls = []

    class FakePicamera2:
        @staticmethod
        def global_camera_info():
            calls.append('global_camera_info')
            return []                              # stop right after the CSI check

    monkeypatch.setattr(det_mod, 'PICAMERA_AVAILABLE', True)
    monkeypatch.setattr(det_mod, 'Picamera2', FakePicamera2, raising=False)
    d = det_mod.DetectorService.__new__(det_mod.DetectorService)
    d.logger = __import__('logging').getLogger('test')
    d.camera = None
    d._initialize_usb_camera = lambda: calls.append('usb') or True
    assert d._initialize_camera() is False
    assert calls == ['global_camera_info']
    assert d._camera_error_reason == 'no_cameras_detected'


def test_gimbal_none_moves_nothing():
    from core.hardware.obsbot_gimbal import build_gimbal
    g = build_gimbal(FakeConfig(dict(OLD_CAMERA, gimbal='none')), 134, 90)
    assert g.kind == 'none' and g.is_initialized()
    assert g.set_pan_tilt(10, 200) is True
    assert g.set_camera_pan(50) is True and g.set_camera_pitch(60) is True
    assert g.pca is None


def test_obsbot_mapping_and_clamp(monkeypatch):
    from core.hardware import obsbot_gimbal as og
    writes = []
    monkeypatch.setattr(og.ObsbotGimbal, '_write', lambda self, c: writes.append(dict(c)) or True)
    g = og.ObsbotGimbal('/dev/null', 134, 90, pan_sign=-1, tilt_sign=1)
    assert writes[0] == {og.CID_ZOOM_ABSOLUTE: og.ZOOM_MIN}       # zoom to minimum at start
    assert g.to_v4l2(134, 90)[:2] == (0, 0)                        # centre = straight ahead
    assert g.to_v4l2(149, 90)[:2] == (-15 * 3600, 0)               # sign applied
    assert g.to_v4l2(134, 100.4)[:2] == (0, 10 * 3600)             # round(deg) * 3600
    assert g.to_v4l2(-10, 250)[:2] == (og.PAN_MAX, og.TILT_MAX)    # clamped
    g.set_pan_tilt(144, 90)
    assert writes[-1] == {og.CID_PAN_ABSOLUTE: -36000, og.CID_TILT_ABSOLUTE: 0}   # one write, both axes
    n = len(writes)
    g.set_pan_tilt(144.2, 90.1)                                    # same rounded value: no USB write
    assert len(writes) == n
    assert og.settle_time(90) == pytest.approx(0.3 + 0.018 * 90)


def test_usb_lores_is_a_plain_stretch_of_main(monkeypatch):
    from core.vision import usb_camera as uc
    monkeypatch.setattr(uc, 'find_usb_device', lambda m: '/dev/fake')
    cam = uc.UsbCamera(match='X')
    cam.configure(cam.create_video_configuration(main={'size': (1280, 720)}, lores={'size': (640, 640)}))
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, 1270:] = (0, 0, 255)                                  # red strip at the right edge (BGR)
    cam._frame, cam._frame_ts, cam._running = frame, __import__('time').monotonic(), True
    (lores, main), md = cam.capture_arrays(['lores', 'main'])
    assert md == {} and main.shape == (720, 1280, 3) and lores.shape == (640, 640, 3)
    assert tuple(lores[320, 639]) == (0, 0, 255)                  # nothing cropped, colour order kept
    assert tuple(main[0, 1279]) == (0, 0, 255)


def test_usb_capture_raises_on_stale_frame(monkeypatch):
    from core.vision import usb_camera as uc
    monkeypatch.setattr(uc, 'find_usb_device', lambda m: '/dev/fake')
    monkeypatch.setattr(uc, 'FRAME_TIMEOUT_S', 0.05)
    cam = uc.UsbCamera(match='X')
    cam.configure({'main': {'size': (64, 48)}, 'lores': None})
    cam._running = True
    with pytest.raises(RuntimeError, match='usb_camera_no_frame'):
        cam.capture_array()
    cam._frame, cam._frame_ts = np.zeros((48, 64, 3), np.uint8), __import__('time').monotonic() - 1.0
    with pytest.raises(RuntimeError, match='usb_camera_no_frame'):
        cam.capture_array()


def test_usb_capture_size_follows_mode(monkeypatch):
    """Profile 1920x1080 is the maximum: coach/idle open at 720p, drive at 1080p."""
    from core.vision import usb_camera as uc
    monkeypatch.setattr(uc, 'find_usb_device', lambda m: '/dev/fake')
    cam = uc.UsbCamera(match='X', width=1920, height=1080)
    for main, want in (((640, 640), (1280, 720)),       # coach
                       ((1280, 720), (1280, 720)),      # idle / silent guardian
                       ((1920, 1080), (1920, 1080))):   # manual / photography
        cam.configure(cam.create_video_configuration(main={'size': main}, lores={'size': (640, 640)}))
        assert (cam.width, cam.height) == want, main
    # A 720p profile never opens bigger than 720p
    small = uc.UsbCamera(match='X', width=1280, height=720)
    small.configure(small.create_video_configuration(main={'size': (1920, 1080)}))
    assert (small.width, small.height) == (1280, 720)
