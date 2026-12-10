"""
Gimbal drivers for robots whose camera aims itself (camera.gimbal in the
robot profile). Drop-in for the parts of ServoController that PanTiltService
uses: is_initialized, set_camera_pan, set_camera_pitch, cleanup, plus
set_pan_tilt (both axes in one write) and wait_settled.

ObsbotGimbal (gimbal: obsbot) — OBSBOT Tiny SE UVC pan/tilt (treatbot2,
2026-12-10). Service-level pan/tilt numbers keep their meaning; only this
layer maps them:
    obsbot_pan_deg  = (pan  - pan_center)  * obsbot_pan_sign
    obsbot_tilt_deg = (tilt - tilt_center) * obsbot_tilt_sign
    v4l2 value      = round(deg) * 3600   (arc-seconds, step 3600), clamped
Both axes go out in one VIDIOC_S_EXT_CTRLS ioctl (v4l2-ctl as fallback).
The position is never read back: on Linux pan_absolute returns the last
value written, not where the gimbal is. The PCA9685 is never touched.

NullGimbal (gimbal: none) — every command succeeds, nothing moves.
"""

import ctypes
import fcntl
import logging
import os
import struct
import subprocess
import threading
import time
from typing import Optional

logger = logging.getLogger('ObsbotGimbal')

# From `v4l2-ctl --list-ctrls` on treatbot2's OBSBOT Tiny SE (2026-12-10).
PAN_MIN, PAN_MAX = -468000, 468000      # pan_absolute, arc-seconds
TILT_MIN, TILT_MAX = -324000, 324000    # tilt_absolute, arc-seconds
ZOOM_MIN = 0                            # zoom_absolute
ARCSEC_PER_DEG = 3600

CID_PAN_ABSOLUTE = 0x009a0908
CID_TILT_ABSOLUTE = 0x009a0909
CID_ZOOM_ABSOLUTE = 0x009a090d
V4L2_CTRL_CLASS_CAMERA = 0x009a0000
VIDIOC_S_EXT_CTRLS = 0xC0205648         # _IOWR('V', 72, struct v4l2_ext_controls), 64-bit

# Settle time before a move reports done: SETTLE_BASE_S + SETTLE_PER_DEG_S * degrees
# (about 1.9 s for 90 degrees).
SETTLE_BASE_S = 0.3
SETTLE_PER_DEG_S = 0.018      # measured 2026-12-10 on tb2: 90 deg settled in 1.64 / 1.84 / 1.97 s (brief model 0.012 gave 1.38 s)


def settle_time(degrees: float) -> float:
    return SETTLE_BASE_S + SETTLE_PER_DEG_S * abs(degrees)


class _NoServoBase:
    """Shared no-PWM behaviour: what PanTiltService needs from a gimbal."""
    kind = 'none'

    def __init__(self, center_pan: float, center_tilt: float):
        self.center_pan = float(center_pan)
        self.center_tilt = float(center_tilt)
        self.current_pan = self.center_pan
        self.current_pitch = self.center_tilt
        self.pca = None                    # nothing on the PCA9685 belongs to this gimbal
        self._settle_until = 0.0
        self._lock = threading.Lock()

    def is_initialized(self) -> bool:
        return True

    def set_camera_pan(self, angle, smooth=False) -> bool:
        return self.set_pan_tilt(angle, self.current_pitch)

    def set_camera_pitch(self, angle, smooth=False) -> bool:
        return self.set_pan_tilt(self.current_pan, angle)

    def set_pan_tilt(self, pan, tilt) -> bool:
        self.current_pan, self.current_pitch = float(pan), float(tilt)
        return True

    def wait_settled(self) -> float:
        """Sleep until the last commanded move has physically finished. Returns seconds slept."""
        remaining = self._settle_until - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
            return remaining
        return 0.0

    def release_all_servos(self) -> None:
        pass

    def get_status(self):
        return {'initialized': True, 'kind': self.kind,
                'current_pan': self.current_pan, 'current_pitch': self.current_pitch}

    def cleanup(self) -> None:
        pass


class NullGimbal(_NoServoBase):
    """camera.gimbal: none — aim commands succeed without moving anything."""
    kind = 'none'


class ObsbotGimbal(_NoServoBase):
    kind = 'obsbot'

    def __init__(self, device: str, center_pan: float, center_tilt: float,
                 pan_sign: int = 1, tilt_sign: int = 1):
        super().__init__(center_pan, center_tilt)
        self.device = device
        self.pan_sign = -1 if pan_sign < 0 else 1
        self.tilt_sign = -1 if tilt_sign < 0 else 1
        self._fd: Optional[int] = None
        self._last_written = None          # (pan_v, tilt_v) last sent to the camera
        self._last_deg = (0.0, 0.0)        # camera degrees of the last write
        self._fallback_logged = False
        logger.info(f"OBSBOT gimbal on {device}: center pan={center_pan} tilt={center_tilt}, "
                    f"signs pan={self.pan_sign} tilt={self.tilt_sign}")
        self._write({CID_ZOOM_ABSOLUTE: ZOOM_MIN})

    # ---------------------------------------------------------------- mapping

    def to_v4l2(self, pan: float, tilt: float):
        """Service pan/tilt -> (pan_v, tilt_v, pan_deg, tilt_deg) for the camera."""
        pan_deg = (float(pan) - self.center_pan) * self.pan_sign
        tilt_deg = (float(tilt) - self.center_tilt) * self.tilt_sign
        pan_v = max(PAN_MIN, min(PAN_MAX, int(round(pan_deg)) * ARCSEC_PER_DEG))
        tilt_v = max(TILT_MIN, min(TILT_MAX, int(round(tilt_deg)) * ARCSEC_PER_DEG))
        return pan_v, tilt_v, pan_v / ARCSEC_PER_DEG, tilt_v / ARCSEC_PER_DEG

    def set_pan_tilt(self, pan, tilt) -> bool:
        pan_v, tilt_v, pan_deg, tilt_deg = self.to_v4l2(pan, tilt)
        with self._lock:
            self.current_pan, self.current_pitch = float(pan), float(tilt)
            if (pan_v, tilt_v) == self._last_written:
                return True
            ok = self._write({CID_PAN_ABSOLUTE: pan_v, CID_TILT_ABSOLUTE: tilt_v})
            if ok:
                moved = max(abs(pan_deg - self._last_deg[0]), abs(tilt_deg - self._last_deg[1]))
                self._last_written = (pan_v, tilt_v)
                self._last_deg = (pan_deg, tilt_deg)
                self._settle_until = max(self._settle_until, time.monotonic() + settle_time(moved))
            return ok

    # ----------------------------------------------------------------- writes

    def _open_fd(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.device, os.O_RDWR | os.O_NONBLOCK)
        return self._fd

    def _close_fd(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def _ioctl(self, controls: dict) -> None:
        items = list(controls.items())
        # struct v4l2_ext_control (packed, 20 bytes): id, size, reserved2, union{s32 value; s64 ...}
        buf = ctypes.create_string_buffer(20 * len(items))
        for i, (cid, value) in enumerate(items):
            struct.pack_into('<IIIq', buf, 20 * i, cid, 0, 0, int(value))
        # struct v4l2_ext_controls (32 bytes): which, count, error_idx, request_fd, reserved, ptr
        arg = bytearray(struct.pack('<IIIiI4xQ', V4L2_CTRL_CLASS_CAMERA, len(items), 0, 0, 0,
                                    ctypes.addressof(buf)))
        fcntl.ioctl(self._open_fd(), VIDIOC_S_EXT_CTRLS, arg)

    def _write(self, controls: dict) -> bool:
        for attempt in (1, 2):
            try:
                self._ioctl(controls)
                return True
            except OSError as e:
                self._close_fd()           # device may have re-enumerated; reopen once
                if attempt == 2:
                    if not self._fallback_logged:
                        logger.warning(f"OBSBOT ioctl failed ({e}); using v4l2-ctl")
                        self._fallback_logged = True
        names = {CID_PAN_ABSOLUTE: 'pan_absolute', CID_TILT_ABSOLUTE: 'tilt_absolute',
                 CID_ZOOM_ABSOLUTE: 'zoom_absolute'}
        arg = ','.join(f'{names[c]}={int(v)}' for c, v in controls.items())
        try:
            r = subprocess.run(['v4l2-ctl', '-d', self.device, f'--set-ctrl={arg}'],
                               capture_output=True, text=True, timeout=2)
            if r.returncode != 0:
                logger.error(f"OBSBOT v4l2-ctl failed: {r.stderr.strip()}")
                return False
            return True
        except Exception as e:
            logger.error(f"OBSBOT gimbal write failed: {e}")
            return False

    def cleanup(self) -> None:
        self._close_fd()


def build_gimbal(config, center_pan: float, center_tilt: float):
    """ObsbotGimbal / NullGimbal per camera.gimbal, or None for 'servo'."""
    cam = config.camera
    kind = cam.gimbal
    if kind == 'none':
        return NullGimbal(center_pan, center_tilt)
    if kind == 'obsbot':
        from core.vision.usb_camera import find_usb_device
        device = find_usb_device(cam.usb_match or 'OBSBOT')
        if device is None:
            raise RuntimeError(f"obsbot gimbal: no /dev/v4l/by-id/*{cam.usb_match}*video-index0")
        return ObsbotGimbal(device, center_pan, center_tilt,
                            pan_sign=cam.obsbot_pan_sign, tilt_sign=cam.obsbot_tilt_sign)
    return None
