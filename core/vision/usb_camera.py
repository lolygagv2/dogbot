"""
UsbCamera — a stand-in for the Picamera2 object, backed by a UVC webcam.

Added 2026-12-10 for the treatbot2 MP&D rebuild (OBSBOT Tiny SE on USB, no
CSI camera). Selected by `camera.source: usb` in the robot profile; every
caller keeps using the Picamera2 method names it already uses.

Colour order: frames are returned exactly as OpenCV decodes them (B,G,R in
memory). Picamera2 "RGB888" arrays are also B,G,R in memory, so downstream
code (WebRTC track, photo_capture, recorder, Hailo path) already expects
this order. Do not add cvtColor here.

Geometry: the lores stream is the main view scaled to the lores size with a
plain stretch (no crop), the same as the CSI dual-stream: libcamera scales
both outputs from the same ISP crop independently in x and y, and the
detection boxes are mapped back with separate sx = w/640, sy = h/640
(photo_capture.py, video_track.py, api/server.py).
"""

import glob
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger('UsbCamera')

BY_ID_DIR = '/dev/v4l/by-id'
FRAME_TIMEOUT_S = 2.0        # first-frame wait, and the oldest frame we hand out
READ_FAIL_REOPEN_S = 3.0     # cap.read() failing this long -> release and reopen
REOPEN_INTERVAL_S = 2.0      # retry period while the device is gone

MODEL_NAME = 'obsbot_tiny_se'

# Capture size follows the mode (2026-12-14, tb2): the profile's usb_width x
# usb_height is the MOST the camera is opened at. A mode whose main stream fits
# in STANDARD_CAPTURE (idle, silent guardian, coach at 640x640) is captured at
# STANDARD_CAPTURE; only bigger ones (manual/drive, photography at 1080p) open
# the camera at the full profile size. Measured on tb2: 1080p MJPG costs
# ~12 ms/frame to decode vs ~4 ms at 720p, and cost coach ~9% of its frames.
STANDARD_CAPTURE = (1280, 720)


def find_usb_device(match: str) -> Optional[str]:
    """First /dev/v4l/by-id/*{match}*video-index0 path, or None."""
    paths = sorted(glob.glob(f'{BY_ID_DIR}/*{match}*video-index0'))
    return paths[0] if paths else None


def _size(stream: Optional[Dict[str, Any]]) -> Optional[Tuple[int, int]]:
    if not stream:
        return None
    size = stream.get('size')
    if not size:
        return None
    return int(size[0]), int(size[1])


class UsbCamera:
    """Picamera2-compatible facade over cv2.VideoCapture(CAP_V4L2)."""

    def __init__(self, match: str = '', width: int = 1280, height: int = 720,
                 fps: int = 30, fourcc: str = 'MJPG'):
        self.match = match
        self.max_width = int(width)        # profile usb_width / usb_height
        self.max_height = int(height)
        self.width = self.max_width        # capture size the next open uses
        self.height = self.max_height
        self.fps = int(fps)
        self.fourcc = (fourcc or 'MJPG')[:4]
        self.device: Optional[str] = None

        self.camera_properties = {'Model': MODEL_NAME}
        self.camera_config: Optional[Dict[str, Any]] = None
        self._sizes: Dict[str, Optional[Tuple[int, int]]] = {'main': None, 'lores': None}

        self._cap = None
        self._lock = threading.Lock()          # newest frame + timestamp
        self._cap_lock = threading.Lock()      # open / release of the capture
        self._frame: Optional[np.ndarray] = None
        self._frame_ts = 0.0                   # time.monotonic() of _frame
        self._new_frame = threading.Event()
        self._running = False
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        self._set_controls_logged = False

        self.device = find_usb_device(match)
        if self.device is None:
            raise RuntimeError(f"usb_camera_not_found: no {BY_ID_DIR}/*{match}*video-index0")
        logger.info(f"USB camera device: {self.device}")

    # ------------------------------------------------------------ properties

    @property
    def is_open(self) -> bool:
        return not self._closed

    @property
    def started(self) -> bool:
        return self._running

    # --------------------------------------------------------- configuration

    def create_video_configuration(self, main=None, lores=None, **kw) -> Dict[str, Any]:
        return {'main': main, 'lores': lores}

    def create_preview_configuration(self, main=None, **kw) -> Dict[str, Any]:
        return {'main': main, 'lores': kw.get('lores')}

    def create_still_configuration(self, main=None, **kw) -> Dict[str, Any]:
        return {'main': main, 'lores': kw.get('lores')}

    def configure(self, config: Optional[Dict[str, Any]]) -> None:
        config = config or {}
        main = _size(config.get('main')) or (self.max_width, self.max_height)
        lores = _size(config.get('lores'))
        self._sizes = {'main': main, 'lores': lores}
        self.camera_config = config
        self.width, self.height = self.capture_size_for(main)
        logger.info(f"USB camera configured: main={main} lores={lores} "
                    f"capture={self.width}x{self.height}")

    def capture_size_for(self, main: Tuple[int, int]) -> Tuple[int, int]:
        """Smallest capture that covers `main`: STANDARD_CAPTURE, or the
        profile maximum when main is bigger. Never above the profile maximum."""
        std_w, std_h = STANDARD_CAPTURE
        if (main[0] <= std_w and main[1] <= std_h
                and std_w <= self.max_width and std_h <= self.max_height):
            return std_w, std_h
        return self.max_width, self.max_height

    # ------------------------------------------------------------- lifecycle

    def _open(self) -> bool:
        """Open the device and set FOURCC, size, fps, buffer size in that order."""
        dev = find_usb_device(self.match) or self.device
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fcc_s = ''.join(chr((fcc >> (8 * i)) & 0xFF) for i in range(4))
        logger.info(
            f"USB camera opened {dev}: accepted fourcc={fcc_s} "
            f"size={int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
            f"fps={cap.get(cv2.CAP_PROP_FPS):.1f} buffersize={int(cap.get(cv2.CAP_PROP_BUFFERSIZE))}"
        )
        self.device = dev
        self._cap = cap
        return True

    def _release_cap(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def start(self, *args, **kw) -> None:
        if self._running:
            return
        if self._closed:
            raise RuntimeError("usb_camera_closed")
        with self._cap_lock:
            if self._cap is None and not self._open():
                raise RuntimeError(f"usb_camera_open_failed: {self.device}")
        with self._lock:
            self._frame = None
            self._frame_ts = 0.0
        self._new_frame.clear()
        self._running = True
        self._thread = threading.Thread(target=self._reader, name='UsbCameraReader', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        self._thread = None
        with self._cap_lock:
            self._release_cap()

    def close(self) -> None:
        self.stop()
        self._closed = True

    def _reader(self) -> None:
        last_ok = time.monotonic()
        next_reopen = 0.0
        while self._running:
            cap = self._cap
            ok, frame = (False, None)
            if cap is not None:
                try:
                    ok, frame = cap.read()
                except Exception:
                    ok, frame = False, None
            now = time.monotonic()
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._frame_ts = now
                self._new_frame.set()
                last_ok = now
                continue
            if not self._running:
                break
            if now - last_ok >= READ_FAIL_REOPEN_S and now >= next_reopen:
                next_reopen = now + REOPEN_INTERVAL_S
                logger.warning(f"USB camera read failing for {now - last_ok:.1f}s - reopening {self.match!r}")
                with self._cap_lock:
                    self._release_cap()
                    if not self._running:
                        break
                    try:
                        if self._open():
                            logger.warning("USB camera reopened")
                            last_ok = time.monotonic()
                    except Exception as e:
                        logger.warning(f"USB camera reopen failed: {e}")
            time.sleep(0.05)

    # --------------------------------------------------------------- capture

    def _newest(self) -> np.ndarray:
        deadline = time.monotonic() + FRAME_TIMEOUT_S
        while True:
            with self._lock:
                frame, ts = self._frame, self._frame_ts
            if frame is not None:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._running:
                raise RuntimeError("usb_camera_no_frame")
            self._new_frame.wait(min(remaining, 0.1))
        if time.monotonic() - ts > FRAME_TIMEOUT_S:
            raise RuntimeError("usb_camera_no_frame")
        return frame

    def _for_stream(self, frame: np.ndarray, name: str) -> np.ndarray:
        size = self._sizes.get(name) if name in ('main', 'lores') else None
        if name not in ('main', 'lores'):
            raise ValueError(f"unknown stream {name!r}")
        if name == 'lores' and size is None:
            raise RuntimeError("lores stream not configured")
        if size is None or (frame.shape[1], frame.shape[0]) == size:
            return frame.copy()
        shrinking = size[0] < frame.shape[1] or size[1] < frame.shape[0]
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)

    def capture_array(self, name: str = 'main', *args, **kw) -> np.ndarray:
        return self._for_stream(self._newest(), name)

    def capture_arrays(self, names: Sequence[str] = ('main',), *args, **kw) -> Tuple[List[np.ndarray], Dict]:
        frame = self._newest()
        return [self._for_stream(frame, n) for n in names], {}

    def capture_metadata(self, *args, **kw) -> Dict[str, Any]:
        return {}

    def set_controls(self, controls: Dict[str, Any]) -> None:
        if not self._set_controls_logged:
            self._set_controls_logged = True
            logger.info(f"set_controls ignored on USB camera (keeps its own auto exposure / WB): {controls}")


def usb_camera_selected(config=None) -> bool:
    """True when the robot profile says camera.source: usb."""
    try:
        if config is None:
            from config.config_loader import get_config
            config = get_config()
        return config.camera.source == 'usb'
    except Exception:
        return False


def usb_camera_from_config(config=None) -> UsbCamera:
    """Build a UsbCamera from the profile's camera.usb_* keys."""
    if config is None:
        from config.config_loader import get_config
        config = get_config()
    cam = config.camera
    return UsbCamera(match=cam.usb_match, width=cam.usb_width, height=cam.usb_height,
                     fps=cam.usb_fps, fourcc=cam.usb_fourcc)
