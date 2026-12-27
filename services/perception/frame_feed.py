#!/usr/bin/env python3
"""
services/perception/frame_feed.py - Frame Feed v1 (shared contract 1.0, 2026-12-26).

Saves small dog crops from frames the detector has ALREADY processed and
sends them to the relay as `photo_upload` kind `frame_sample`. Everything is
behind the config key `frame_feed_enabled` (default false): while it is false
no thread runs, no file is written, no row is added and nothing is uploaded.

  detection loop --feed_frame()--> bounded queue (64) --> worker thread
       (references only, < 1 ms)                           crop, JPEG, disk, DB
  cue / beam / bark --request_burst()--> worker             (never the caller)
  sender thread: oldest unsent first, <= 2 per second, only while the relay
       is connected and no live video session is running.

Never starts an inference, never moves the gimbal, never saves a full frame
or audio. A frame that only repeats cached detections (the pipeline's rate
limit) is not a processed frame and is skipped.

Config: `frame_feed_enabled` lives in the robot's settings table (written by
`set_frame_feed`, survives a restart); the robot profile key of the same name
is only the default. `camera_id` is a robot profile key.

Disk: <media>/frame_feed/{sample_id}.jpg, one row per sample in
`frame_sample_local` (wimz.db). Deleted 7 days after capture; over 1500 MB the
oldest sent go first, then the oldest unsent.
"""
import logging
import os
import queue
import random
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger('FrameFeed')

# ---- contract F10 (names and values are final) ---------------------------
FF_MIN_DET_CONF = 0.40
FF_MAX_BOXES_PER_FRAME = 2
FF_CROP_PAD_FRAC = 0.15
FF_CROP_LONG_EDGE_PX = 512
FF_JPEG_QUALITY = 85
FF_PERIOD_S = 2.0
FF_STILL_PERIOD_S = 300
FF_STILL_CENTER_FRAC = 0.03
FF_STILL_SIZE_FRAC = 0.10
FF_CLOSE_CALL_MIN_CONF = 0.40
FF_CLOSE_CALL_MIN_INTERVAL_S = 5
FF_RANDOM_PERIOD_S = 600
FF_RANDOM_WAIT_S = 60
FF_BURST_FPS = 5
FF_BURST_PRE_S = 1.0
FF_BURST_POST_S = 2.0
FF_BARK_BURST_MIN_INTERVAL_S = 30
FF_TAG_BURST_S = 6.0
FF_TAG_MIN_INTERVAL_S = 8
FF_TAG_TEXT_MAX_CHARS = 40
FF_TAG_REPLY_TIMEOUT_S = 10
FF_MAX_SAMPLES_PER_DAY = 2000
FF_MAX_PERIODIC_PER_DAY = 800
FF_MAX_PERIODIC_PER_HOUR = 60
FF_MAX_BURSTS_PER_DAY = 60
FF_MAX_TAG_BURSTS_PER_DAY = 100
FF_QUEUE_SIZE = 64
FF_ROBOT_DISK_MAX_MB = 1500
FF_ROBOT_DISK_DAYS = 7
FF_PROTECTED_FILE = 'protected_ids.txt'   # sample ids prune() must never delete
FF_UPLOAD_MAX_PER_S = 2
# ---------------------------------------------------------------------------

REASONS = ('periodic', 'close_call', 'random', 'cue', 'treat', 'bark', 'tag', 'import')
SETTING_KEY = 'frame_feed_enabled'
SUBFOLDER = 'frame_feed'
TABLE = 'frame_sample_local'
CAMERA_IDS = ('imx708_wide', 'imx708_noir', 'imx462', 'obsbot_tiny_se')

LABEL_FLIP_WINDOW_S = 1.0          # close_call: 2 or more label changes inside this
TRACK_MATCH_FRAC = 0.15            # same dog box as last frame when its centre moved less than this
TRACK_FORGET_S = 3.0
TAG_REPLY_BUDGET_S = 7.2           # tag_burst answers inside 7.5 s of receipt
ACK_RETRY_S = (30.0, 300.0, 3600.0)   # resend a sample the relay did not acknowledge
PRUNE_EVERY_S = 3600.0

_COLUMNS = ('sample_id', 'captured_at', 'reason', 'burst_id', 'burst_seq', 'tag_text', 'mode', 'cue',
            'box_x', 'box_y', 'box_w', 'box_h', 'box_conf', 'frame_w', 'frame_h', 'light_level',
            'ir_mode', 'pan_deg', 'tilt_deg', 'camera_id', 'local_label', 'local_conf', 'dog_id',
            'detector_model', 'pose_model', 'file_path', 'sent', 'sent_at')

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    sample_id TEXT PRIMARY KEY,
    captured_at TEXT NOT NULL,
    reason TEXT NOT NULL,
    burst_id TEXT, burst_seq INTEGER, tag_text TEXT,
    mode TEXT NOT NULL, cue TEXT,
    box_x REAL, box_y REAL, box_w REAL, box_h REAL, box_conf REAL,
    frame_w INTEGER, frame_h INTEGER,
    light_level INTEGER, ir_mode INTEGER,
    pan_deg REAL, tilt_deg REAL,
    camera_id TEXT,
    local_label TEXT, local_conf REAL,
    dog_id TEXT,
    detector_model TEXT, pose_model TEXT,
    file_path TEXT NOT NULL,
    sent INTEGER NOT NULL DEFAULT 0,
    sent_at TEXT,
    captured_ts REAL NOT NULL,
    bytes INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_attempt_ts REAL,
    rejected INTEGER NOT NULL DEFAULT 0,
    reject_error TEXT,
    label_source TEXT
);
CREATE INDEX IF NOT EXISTS idx_{TABLE}_unsent ON {TABLE} (sent, captured_ts);
"""


def iso_z(ts: float) -> str:
    return (datetime.fromtimestamp(ts, tz=timezone.utc)
            .isoformat(timespec='milliseconds').replace('+00:00', 'Z'))


def local_day(ts: float) -> str:
    return time.strftime('%Y-%m-%d', time.localtime(ts))


def local_hour(ts: float) -> str:
    return time.strftime('%Y-%m-%d %H', time.localtime(ts))


def crop_jpeg(frame, box: Dict[str, float]) -> Optional[bytes]:
    """Contract F2 crop: box padded 15 % each side, clamped, long edge 512 px
    (downscale only), JPEG quality 85, nothing drawn."""
    import cv2
    h, w = frame.shape[:2]
    x1 = (box['x'] - FF_CROP_PAD_FRAC * box['w']) * w
    x2 = (box['x'] + box['w'] + FF_CROP_PAD_FRAC * box['w']) * w
    y1 = (box['y'] - FF_CROP_PAD_FRAC * box['h']) * h
    y2 = (box['y'] + box['h'] + FF_CROP_PAD_FRAC * box['h']) * h
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = frame[y1:y2, x1:x2]
    scale = FF_CROP_LONG_EDGE_PX / float(max(crop.shape[:2]))
    if scale < 1.0:
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, FF_JPEG_QUALITY])
    return enc.tobytes() if ok else None


class _Burst:
    __slots__ = ('burst_id', 'reason', 'cue', 'tag_text', 'start', 'slots', 'filled', 'saved', 'done')

    def __init__(self, burst_id, reason, cue, tag_text, start, slots):
        self.burst_id, self.reason, self.cue, self.tag_text = burst_id, reason, cue, tag_text
        self.start, self.slots = start, slots
        self.filled: set = set()
        self.saved = 0
        self.done = threading.Event()

    def slot_for(self, mono: float) -> Optional[int]:
        """The burst_seq this frame time falls on, or None. Slot i covers
        [i, i+1) / 5 s from the start and takes the first frame inside it, so
        burst_seq 5 of a cue/treat/bark burst is the first frame at or after
        the trigger."""
        i = int((mono - self.start) * FF_BURST_FPS + 1e-6)
        return i if (mono - self.start) >= -1e-6 and 0 <= i < self.slots else None

    def over(self, mono: float) -> bool:
        return mono >= self.start + self.slots / FF_BURST_FPS


class FrameFeed:
    def __init__(self, *, media_dir: Optional[Path] = None, db_path: Optional[Path] = None,
                 settings=None, camera_id: Optional[str] = None, context=None,
                 thresholds: Optional[Dict[str, float]] = None, models: Optional[Tuple[str, str]] = None,
                 wall=time.time, rng: Optional[random.Random] = None, prepare_tag=None):
        self._media_dir = Path(media_dir) if media_dir else None
        self._db_path = Path(db_path) if db_path else None
        self._settings = settings
        self._camera_id = camera_id
        self._context = context or _robot_context
        self._thresholds = thresholds
        self._models = models
        self._wall = wall
        self._rng = rng or random.Random()
        self._prepare_tag = prepare_tag or _robot_prepare_tag

        self._enabled: Optional[bool] = None
        self._lock = threading.RLock()
        self._q: "queue.Queue" = queue.Queue(maxsize=FF_QUEUE_SIZE)
        self._requests: deque = deque()          # burst requests (append is atomic)
        self._running = False
        self._worker: Optional[threading.Thread] = None
        self._sender: Optional[threading.Thread] = None
        self._wake_sender = threading.Event()
        self._db: Optional[sqlite3.Connection] = None
        self._db_lock = threading.Lock()

        # worker-only state
        self._last_inference = None
        self._ring: deque = deque()              # processed frames of the last FF_BURST_PRE_S
        self._tracks: List[Dict[str, Any]] = []
        self._bursts: List[_Burst] = []
        self._next_periodic = 0.0
        self._last_close_call = -1e9
        self._next_random = None
        self._random_until = None
        self._last_bark_burst = -1e9
        self._last_tag_burst = -1e9
        self._last_treat_fire = None
        self._last_prune = 0.0
        self._last_drop_log = 0.0
        self._geo = None                         # own geometric classifier for per-frame guesses

        # counters
        self.dropped = 0
        self._dropped_logged = 0
        self._day = None
        self._hour = None
        self._n_day = 0                          # all samples except tag bursts
        self._n_periodic_day = 0
        self._n_periodic_hour = 0
        self._n_bursts_day = 0
        self._n_tag_bursts_day = 0
        self._saved_today = 0
        self._sent_today = 0
        self._unsent = 0
        self._counts_loaded = False

    # ------------------------------------------------------------- config

    def _store(self):
        if self._settings is None:
            from core.store import get_store
            self._settings = get_store()
        return self._settings

    def enabled(self) -> bool:
        if self._enabled is None:
            val = None
            try:
                val = self._store().get_setting(SETTING_KEY)
            except Exception as e:
                logger.debug(f"[FF] setting read failed: {e}")
            if val is None:
                try:
                    from config.config_loader import get_config
                    val = get_config().raw.get(SETTING_KEY, False)
                except Exception:
                    val = False
            self._enabled = val is True or str(val).strip().lower() in ('1', 'true', 'yes', 'on')
        return self._enabled

    def camera_id(self) -> Optional[str]:
        if self._camera_id is None:
            try:
                from config.config_loader import get_config
                self._camera_id = get_config().raw.get('camera_id') or ''
            except Exception:
                self._camera_id = ''
        return self._camera_id or None

    def set_enabled(self, enabled: bool) -> bool:
        """Write the config key to disk and apply it at once."""
        enabled = bool(enabled)
        self._store().set_setting(SETTING_KEY, 'true' if enabled else 'false')
        with self._lock:
            changed = self._enabled != enabled
            self._enabled = enabled
        if enabled:
            self.start()
        else:
            self._drain()
        if changed:
            logger.info(f"[FF] frame_feed_enabled = {enabled}")
        return enabled

    def _drain(self) -> None:
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self._requests.clear()

    # ------------------------------------------------------------- lifecycle

    def start(self) -> bool:
        """Start the worker and sender. Does nothing while the flag is off."""
        if not self.enabled():
            return False
        if not self.camera_id():
            logger.warning("[FF] robot profile has no camera_id; frame feed stays idle")
            return False
        with self._lock:
            if self._running:
                return True
            self._open_db()
            self._load_counts()
            self._running = True
            self._worker = threading.Thread(target=self._worker_loop, daemon=True, name='FrameFeedWorker')
            self._sender = threading.Thread(target=self._sender_loop, daemon=True, name='FrameFeedSend')
            self._worker.start()
            self._sender.start()
        logger.info(f"[FF] frame feed on -> {self._dir()} camera_id={self.camera_id()}")
        return True

    def stop(self) -> None:
        self._running = False
        self._wake_sender.set()

    def _dir(self) -> Path:
        if self._media_dir is None:
            from core.data.wimz_store import MEDIA_DIR
            self._media_dir = Path(MEDIA_DIR)
        return self._media_dir / SUBFOLDER

    def _open_db(self) -> None:
        if self._db is not None:
            return
        if self._db_path is None:
            from core.data.wimz_store import DB_PATH
            self._db_path = Path(DB_PATH)
        self._dir().mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(self._db_path), timeout=10.0, check_same_thread=False)
        db.executescript(_SCHEMA)
        have = {r[1] for r in db.execute(f"PRAGMA table_info({TABLE})")}
        if 'rejected' not in have:              # table made before the reject rule
            db.execute(f"ALTER TABLE {TABLE} ADD COLUMN rejected INTEGER NOT NULL DEFAULT 0")
        if 'reject_error' not in have:
            db.execute(f"ALTER TABLE {TABLE} ADD COLUMN reject_error TEXT")
        if 'label_source' not in have:          # 'pipeline' | 'frame_guess' (sent as label_source)
            db.execute(f"ALTER TABLE {TABLE} ADD COLUMN label_source TEXT")
        db.commit()
        self._db = db

    def _sql(self, sql: str, args: tuple = (), fetch: bool = False):
        with self._db_lock:
            cur = self._db.execute(sql, args)
            rows = cur.fetchall() if fetch else None
            if not fetch:
                self._db.commit()
            return rows

    def _load_counts(self) -> None:
        now = self._wall()
        self._day, self._hour = local_day(now), local_hour(now)
        day_start = time.mktime(time.strptime(self._day, '%Y-%m-%d'))
        hour_start = time.mktime(time.strptime(self._hour, '%Y-%m-%d %H'))
        q = lambda sql, *a: (self._sql(sql, a, fetch=True)[0][0] or 0)   # noqa: E731
        self._saved_today = q(f"SELECT COUNT(*) FROM {TABLE} WHERE captured_ts >= ?", day_start)
        self._n_day = q(f"SELECT COUNT(*) FROM {TABLE} WHERE captured_ts >= ? AND reason != 'tag'", day_start)
        self._n_periodic_day = q(f"SELECT COUNT(*) FROM {TABLE} WHERE captured_ts >= ? AND reason = 'periodic'", day_start)
        self._n_periodic_hour = q(f"SELECT COUNT(*) FROM {TABLE} WHERE captured_ts >= ? AND reason = 'periodic'", hour_start)
        self._n_bursts_day = q(f"SELECT COUNT(DISTINCT burst_id) FROM {TABLE} WHERE captured_ts >= ? "
                               f"AND reason IN ('cue','treat','bark')", day_start)
        self._n_tag_bursts_day = q(f"SELECT COUNT(DISTINCT burst_id) FROM {TABLE} WHERE captured_ts >= ? "
                                   f"AND reason = 'tag'", day_start)
        self._sent_today = q(f"SELECT COUNT(*) FROM {TABLE} WHERE sent = 1 AND sent_at >= ?",
                             iso_z(day_start))
        self._unsent = q(f"SELECT COUNT(*) FROM {TABLE} WHERE sent = 0 AND rejected = 0")
        self._counts_loaded = True

    def _roll_clock(self, now: float) -> None:
        day, hour = local_day(now), local_hour(now)
        if day != self._day:
            self._day = day
            self._n_day = self._n_periodic_day = self._n_bursts_day = self._n_tag_bursts_day = 0
            self._saved_today = self._sent_today = 0
        if hour != self._hour:
            self._hour = hour
            self._n_periodic_hour = 0

    # ------------------------------------------------------------- producers (never block)

    def feed(self, frame, mono: float, wall: float, dogs, behaviors, mode: str, inference_id=None,
             poses=None) -> None:
        """Called by the detection loop for every processed frame. Copies
        references and returns; a full queue drops the item."""
        if not self._enabled or not self._running:
            return
        try:
            self._q.put_nowait((frame, mono, wall, dogs, behaviors, mode, inference_id, poses))
        except queue.Full:
            self.dropped += 1

    def request_burst(self, reason: str, cue: Optional[str] = None,
                      tag_text: Optional[str] = None) -> Optional[_Burst]:
        """Ask for a burst around now. Returns at once; the worker does the rest."""
        if not self._enabled or not self._running or reason not in ('cue', 'treat', 'bark', 'tag'):
            return None
        from core.data.ids import uuid7
        mono = time.monotonic()
        if reason == 'tag':
            burst = _Burst(uuid7(), 'tag', None, tag_text, mono, int(FF_TAG_BURST_S * FF_BURST_FPS))
        else:
            burst = _Burst(uuid7(), reason, cue if reason == 'cue' else None, None, mono - FF_BURST_PRE_S,
                           int((FF_BURST_PRE_S + FF_BURST_POST_S) * FF_BURST_FPS))
        self._requests.append((burst, mono))
        return burst

    def on_beam(self, dispenser, break_mono: float) -> None:
        """Dispenser beam callback (GPIO thread): one treat burst per dispense."""
        if not self._enabled or not self._running:
            return
        try:
            if not dispenser.is_dispensing:
                return                              # unjam / calibration / stray break
            fire = dispenser.dispense_started_mono
            if fire == self._last_treat_fire:
                return                              # second treat of the same dispense
            self._last_treat_fire = fire
        except Exception:
            return
        self.request_burst('treat')

    def tag_burst(self, tag_text: Any) -> Dict[str, Any]:
        """Contract F4. Blocks the calling command thread (never the detection
        loop) until the burst is finished. -> {'burst_id', 'frames_saved'} or
        {'refused': reason}."""
        if not self.enabled():
            return {'refused': 'feature_disabled'}
        if not isinstance(tag_text, str) or not (1 <= len(tag_text.strip()) and len(tag_text) <= FF_TAG_TEXT_MAX_CHARS):
            return {'refused': 'invalid_tag_text'}
        now = time.monotonic()
        with self._lock:
            self._roll_clock(self._wall())
            if now - self._last_tag_burst < FF_TAG_MIN_INTERVAL_S \
                    or self._n_tag_bursts_day >= FF_MAX_TAG_BURSTS_PER_DAY:
                return {'refused': 'rate_limited'}
            if not self._running and not self.start():
                return {'refused': 'feature_disabled'}
            # idle / manual run no detection of their own: ask the loop for a
            # detection window for the burst. A sleeping robot refuses.
            try:
                why_not = self._prepare_tag(FF_TAG_BURST_S + 0.5)
            except Exception as e:
                logger.debug(f"[FF] tag prepare: {e}")
                why_not = None
            if why_not:
                return {'refused': why_not}
            self._last_tag_burst = now
            self._n_tag_bursts_day += 1
        burst = self.request_burst('tag', tag_text=tag_text)
        if burst is None:
            return {'refused': 'feature_disabled'}
        burst.done.wait(TAG_REPLY_BUDGET_S - (time.monotonic() - now))
        return {'burst_id': burst.burst_id, 'frames_saved': int(burst.saved)}

    # ------------------------------------------------------------- worker

    def _worker_loop(self) -> None:
        while self._running:
            try:
                item = self._q.get(timeout=0.1)
            except queue.Empty:
                item = None
            try:
                if not self._enabled:
                    self._ring.clear()
                    self._close_bursts(force=True)
                    time.sleep(0.2)
                    continue
                if item is not None:
                    self._process(item)
                self._take_requests()
                self._close_bursts()
                self._housekeeping()
            except Exception as e:
                logger.error(f"[FF] worker error: {e}", exc_info=True)

    def _housekeeping(self) -> None:
        now = time.monotonic()
        if self.dropped > self._dropped_logged and now - self._last_drop_log >= 60.0:
            logger.warning(f"[FF] queue full: {self.dropped - self._dropped_logged} frame(s) dropped "
                           f"in the last minute ({self.dropped} since start)")
            self._dropped_logged = self.dropped
            self._last_drop_log = now
        if now - self._last_prune >= PRUNE_EVERY_S:
            self._last_prune = now
            self.prune()

    @staticmethod
    def _boxes(frame_shape, dogs) -> List[Dict[str, Any]]:
        """Detector boxes as fractions of the frame they were found on."""
        h, w = frame_shape
        out = []
        for i, d in enumerate(dogs or []):
            try:
                conf = float(d.confidence)
                if conf < FF_MIN_DET_CONF:
                    continue
                x, y = max(0.0, d.x1 / w), max(0.0, d.y1 / h)
                out.append({'x': x, 'y': y, 'w': min(1.0 - x, (d.x2 - d.x1) / w),
                            'h': min(1.0 - y, (d.y2 - d.y1) / h), 'conf': conf, 'index': i})
            except Exception:
                continue
        out.sort(key=lambda b: -b['conf'])
        return out[:FF_MAX_BOXES_PER_FRAME]

    def _frame_guess(self, dogs, poses, index: int, frame_hw=None, ai_size=None) -> Tuple[Optional[str], Optional[float]]:
        """Still-pose label (sit / stand / lie) for one box from this frame's
        keypoints: the pipeline's own geometric rules, without its vote,
        cooldown or single-frame spin. Worker thread; a few float operations,
        no model, no inference."""
        try:
            det = dogs[index]
            pose = next((p for p in poses if p is not None and
                         (p.detection is det or (p.detection.x1, p.detection.y1, p.detection.x2, p.detection.y2)
                          == (det.x1, det.y1, det.x2, det.y2))), None)
            if pose is None or pose.keypoints is None:
                return None, None
            if self._geo is None:
                from services.ai.geometric_classifier import GeometricClassifier
                self._geo = GeometricClassifier()
            import numpy as np
            geo, kpts = self._geo, np.asarray(pose.keypoints, dtype=float)
            bbox = (det.x1, det.y1, det.x2, det.y2)
            # The AI frame is always 640x640. When the stream is not square
            # (720p in Silent Guardian) the AI frame is that picture SQUEEZED,
            # so boxes look 1.78x too tall. Put the points back in the
            # stream's proportions before reading the pose.
            if frame_hw and ai_size and ai_size[0] and ai_size[1]:
                sx, sy = frame_hw[1] / float(ai_size[1]), frame_hw[0] / float(ai_size[0])
                if abs(sx - sy) > 1e-3:
                    kpts = kpts.copy(); kpts[:, 0] *= sx; kpts[:, 1] *= sy
                    bbox = (det.x1 * sx, det.y1 * sy, det.x2 * sx, det.y2 * sy)
            bottom = (det.y2 / float(ai_size[0])) if ai_size and ai_size[0] else None
            label, conf, _how = geo.classify_still(kpts, bbox, box_bottom_frac=bottom)
            if label == 'unclear':               # the view cannot show the pose: no guess
                return None, None
            return str(label), float(conf)
        except Exception as e:
            logger.debug(f"[FF] frame guess: {e}")
            return None, None

    def _threshold(self, label: str) -> Optional[float]:
        if self._thresholds is None:
            try:
                from core.behavior_interpreter import get_behavior_interpreter
                self._thresholds = dict(get_behavior_interpreter().get_confidence_thresholds())
            except Exception as e:
                logger.debug(f"[FF] thresholds unavailable: {e}")
                self._thresholds = {}
        return self._thresholds.get(label)

    def _process(self, item) -> None:
        frame, mono, wall, dogs, behaviors, mode, inference_id = item[:7]
        poses = item[7] if len(item) > 7 else None
        if frame is None:
            return
        if inference_id is not None:
            if inference_id == self._last_inference:
                return                          # cached detections: not a processed frame
            self._last_inference = inference_id
        ctx = self._context()
        # Boxes are in the pixels of the AI frame; ctx['ai_size'] is its (h, w).
        boxes = self._boxes(ctx.get('ai_size') or frame.shape[:2], dogs)
        labels = {}
        for b in behaviors or []:
            idx = getattr(b, 'dog_index', -1)
            if idx >= 0:
                labels[idx] = (str(b.behavior), float(b.confidence))
        for box in boxes:
            box['label'], box['label_conf'] = labels.get(box['index'], (None, None))
            # The pipeline gives a label only on some frames (never in Silent
            # Guardian; in Coach only when its vote and cooldown allow). For
            # the others, read the still pose of THIS frame from the keypoints
            # the pose model already produced, so every saved crop carries the
            # robot's guess. Sampling rules keep using the pipeline label only.
            box['guess'], box['guess_conf'] = (None, None)
            if box['label'] is None and poses:
                box['guess'], box['guess_conf'] = self._frame_guess(
                    dogs, poses, box['index'], frame.shape[:2], ctx.get('ai_size'))
        try:
            from core.state import contract_mode
            mode = contract_mode(mode)          # one of the five contract modes
        except Exception:
            pass
        rec = {'frame': frame, 'mono': mono, 'wall': wall, 'boxes': boxes, 'mode': mode, 'ctx': ctx}
        self._ring.append(rec)
        while self._ring and mono - self._ring[0]['mono'] > FF_BURST_PRE_S + 1.0 / FF_BURST_FPS:
            self._ring.popleft()
        self._roll_clock(wall)
        self._track(rec)
        self._take_requests()
        for burst in self._bursts:
            self._burst_frame(burst, rec)
        if boxes:
            self._singles(rec)

    # ---- tracks (which box is the same dog box as before) --------------

    def _track(self, rec) -> None:
        mono = rec['mono']
        self._tracks = [t for t in self._tracks if mono - t['seen'] <= TRACK_FORGET_S]
        free = list(self._tracks)
        for box in rec['boxes']:
            cx, cy = box['x'] + box['w'] / 2, box['y'] + box['h'] / 2
            best = None
            for t in free:
                d = max(abs(cx - t['cx']), abs(cy - t['cy']))
                if d <= TRACK_MATCH_FRAC and (best is None or d < best[0]):
                    best = (d, t)
            if best is None:
                t = {'changes': deque(), 'label': box['label'], 'periodic': None}
                self._tracks.append(t)
            else:
                t = best[1]
                free.remove(t)
                if box['label'] is not None:
                    if t['label'] is not None and box['label'] != t['label']:
                        t['changes'].append(mono)
                    t['label'] = box['label']
            while t['changes'] and mono - t['changes'][0] > LABEL_FLIP_WINDOW_S:
                t['changes'].popleft()
            t.update(cx=cx, cy=cy, seen=mono)
            box['track'] = t

    # ---- single samples -------------------------------------------------

    def _singles(self, rec) -> None:
        mono, boxes = rec['mono'], rec['boxes']
        taken = set()

        # close_call: at most one per 5 s
        if mono - self._last_close_call >= FF_CLOSE_CALL_MIN_INTERVAL_S:
            for i, box in enumerate(boxes):
                thr = self._threshold(box['label']) if box['label'] else None
                near = (box['label_conf'] is not None and thr is not None
                        and FF_CLOSE_CALL_MIN_CONF <= box['label_conf'] < thr)
                flips = len(box['track']['changes']) >= 2
                if near or flips:
                    if self._save(rec, box, 'close_call'):
                        self._last_close_call = mono
                        taken.add(i)
                    break

        # random: every 600 s, the first frame with a dog box in the next 60 s
        if self._next_random is None:
            self._next_random = mono + FF_RANDOM_PERIOD_S
        if mono >= self._next_random:
            # the most recent time the timer fired; its turn is open for 60 s
            fire = self._next_random + int((mono - self._next_random) // FF_RANDOM_PERIOD_S) * FF_RANDOM_PERIOD_S
            self._next_random = fire + FF_RANDOM_PERIOD_S
            self._random_until = fire + FF_RANDOM_WAIT_S
        if self._random_until is not None:
            if mono > self._random_until:
                self._random_until = None
            else:
                for i, box in enumerate(boxes):
                    if i not in taken and self._save(rec, box, 'random'):
                        taken.add(i)
                self._random_until = None

        # periodic: every 2.0 s while a dog box is present
        if mono >= self._next_periodic:
            self._next_periodic = mono + FF_PERIOD_S
            for i, box in enumerate(boxes):
                if i in taken:
                    continue
                last = box['track']['periodic']
                if last is not None and self._is_still(box, last) \
                        and mono - last['mono'] < FF_STILL_PERIOD_S:
                    continue
                if self._save(rec, box, 'periodic'):
                    box['track']['periodic'] = {'mono': mono, 'cx': box['x'] + box['w'] / 2,
                                                'cy': box['y'] + box['h'] / 2, 'w': box['w'],
                                                'h': box['h'], 'label': box['label']}

    @staticmethod
    def _is_still(box, last) -> bool:
        cx, cy = box['x'] + box['w'] / 2, box['y'] + box['h'] / 2
        return (abs(cx - last['cx']) < FF_STILL_CENTER_FRAC and abs(cy - last['cy']) < FF_STILL_CENTER_FRAC
                and abs(box['w'] - last['w']) < FF_STILL_SIZE_FRAC * last['w']
                and abs(box['h'] - last['h']) < FF_STILL_SIZE_FRAC * last['h']
                and box['label'] == last['label'])

    # ---- bursts ---------------------------------------------------------

    def _take_requests(self) -> None:
        while self._requests:
            try:
                burst, mono = self._requests.popleft()
            except IndexError:
                break
            if burst.reason != 'tag':
                self._roll_clock(self._wall())
                if burst.reason == 'bark':
                    if mono - self._last_bark_burst < FF_BARK_BURST_MIN_INTERVAL_S:
                        burst.done.set()
                        continue
                if self._n_bursts_day >= FF_MAX_BURSTS_PER_DAY:
                    burst.done.set()
                    continue
                if burst.reason == 'bark':
                    self._last_bark_burst = mono
                self._n_bursts_day += 1
            self._bursts.append(burst)
            # frames from before the trigger come out of the ring buffer
            for rec in list(self._ring):
                self._burst_frame(burst, rec)

    def _burst_frame(self, burst: _Burst, rec) -> None:
        slot = burst.slot_for(rec['mono'])
        if slot is None or slot in burst.filled or not rec['boxes']:
            return
        burst.filled.add(slot)
        if self._save(rec, rec['boxes'][0], burst.reason, burst=burst, seq=slot):
            burst.saved += 1

    def _close_bursts(self, force: bool = False) -> None:
        if not self._bursts:
            return
        now = time.monotonic()
        keep = []
        for b in self._bursts:
            if force or b.over(now):
                b.done.set()
            else:
                keep.append(b)
        self._bursts = keep

    # ---- saving (worker thread only) -----------------------------------

    def _cap_ok(self, reason: str) -> bool:
        if reason == 'tag':
            return True                         # never blocked by the 2000 cap
        if self._n_day >= FF_MAX_SAMPLES_PER_DAY:
            return False
        if reason == 'periodic' and (self._n_periodic_day >= FF_MAX_PERIODIC_PER_DAY
                                     or self._n_periodic_hour >= FF_MAX_PERIODIC_PER_HOUR):
            return False
        return True

    def _save(self, rec, box, reason: str, burst: Optional[_Burst] = None, seq: Optional[int] = None) -> bool:
        if not self._cap_ok(reason):
            return False
        frame = rec['frame']
        jpeg = crop_jpeg(frame, box)
        if not jpeg:
            return False
        from core.data.ids import uuid7
        from services.media.treat_evidence import light_level
        ctx = rec['ctx']
        sample_id = uuid7()
        path = self._dir() / f"{sample_id}.jpg"
        tmp = self._dir() / f".{sample_id}.jpg.tmp"
        tmp.write_bytes(jpeg)
        os.replace(tmp, path)
        det_model, pose_model = self._models or ctx.get('models') or ('', '')
        ir = ctx.get('ir_mode')
        row = {
            'sample_id': sample_id, 'captured_at': iso_z(rec['wall']), 'reason': reason,
            'burst_id': burst.burst_id if burst else None, 'burst_seq': seq,
            'tag_text': burst.tag_text if burst and reason == 'tag' else None,
            'mode': rec['mode'], 'cue': burst.cue if burst and reason == 'cue' else None,
            'box_x': round(box['x'], 4), 'box_y': round(box['y'], 4), 'box_w': round(box['w'], 4),
            'box_h': round(box['h'], 4), 'box_conf': round(box['conf'], 3),
            'frame_w': int(frame.shape[1]), 'frame_h': int(frame.shape[0]),
            'light_level': light_level(frame), 'ir_mode': None if ir is None else int(bool(ir)),
            'pan_deg': ctx.get('pan_deg'), 'tilt_deg': ctx.get('tilt_deg'),
            'camera_id': self.camera_id(),
            'local_label': box.get('label') or box.get('guess'),
            'local_conf': (round(box['label_conf'], 3) if box.get('label') and box.get('label_conf') is not None
                           else round(box['guess_conf'], 3) if box.get('guess') else None),
            'dog_id': ctx.get('dog_id'), 'detector_model': det_model, 'pose_model': pose_model,
            'file_path': str(path), 'sent': 0, 'sent_at': None,
        }
        cols = list(_COLUMNS) + ['captured_ts', 'bytes', 'label_source']
        vals = [row[c] for c in _COLUMNS] + [float(rec['wall']), len(jpeg),
                                             'pipeline' if box.get('label') else
                                             'frame_guess' if box.get('guess') else None]
        self._sql(f"INSERT INTO {TABLE} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", tuple(vals))
        if reason != 'tag':
            self._n_day += 1
        if reason == 'periodic':
            self._n_periodic_day += 1
            self._n_periodic_hour += 1
        self._saved_today += 1
        self._unsent += 1
        self._wake_sender.set()
        return True

    # ------------------------------------------------------------- disk rules

    def _protected_ids(self) -> set:
        """Sample ids listed in <frame feed folder>/protected_ids.txt (one per
        line) are never deleted by prune(): frames kept as an evaluation set.
        Remove the line, or the file, to let the normal rules apply again."""
        try:
            with open(self._dir() / FF_PROTECTED_FILE) as f:
                return {ln.strip() for ln in f if ln.strip() and not ln.startswith('#')}
        except OSError:
            return set()

    def prune(self, now: Optional[float] = None) -> int:
        """7 days after capture, sent or not; over 1500 MB the oldest sent
        first, then the oldest unsent."""
        if self._db is None:
            return 0
        now = now if now is not None else self._wall()
        protected = self._protected_ids()
        doomed = [r for r in self._sql(f"SELECT sample_id, file_path FROM {TABLE} WHERE captured_ts < ?",
                                       (now - FF_ROBOT_DISK_DAYS * 86400.0,), fetch=True)
                  if r[0] not in protected]
        total = self._sql(f"SELECT COALESCE(SUM(bytes), 0) FROM {TABLE} WHERE captured_ts >= ?",
                          (now - FF_ROBOT_DISK_DAYS * 86400.0,), fetch=True)[0][0]
        limit = FF_ROBOT_DISK_MAX_MB * 1024 * 1024
        if total > limit:
            rows = self._sql(f"SELECT sample_id, file_path, bytes FROM {TABLE} WHERE captured_ts >= ? "
                             f"ORDER BY (sent + rejected) DESC, captured_ts ASC",
                             (now - FF_ROBOT_DISK_DAYS * 86400.0,), fetch=True)
            for sid, fp, nbytes in rows:
                if total <= limit:
                    break
                if sid in protected:
                    continue
                doomed.append((sid, fp))
                total -= nbytes
        for sid, fp in doomed:
            try:
                os.unlink(fp)
            except OSError:
                pass
            self._sql(f"DELETE FROM {TABLE} WHERE sample_id = ?", (sid,))
        if doomed:
            self._unsent = self._sql(f"SELECT COUNT(*) FROM {TABLE} WHERE sent = 0 AND rejected = 0",
                                     fetch=True)[0][0]
            logger.info(f"[FF] pruned {len(doomed)} sample(s)")
        return len(doomed)

    # ------------------------------------------------------------- upload (contract F3)

    @staticmethod
    def meta_for(row: Dict[str, Any]) -> Dict[str, Any]:
        ir = row['ir_mode']
        return {
            'kind': 'frame_sample', 'sample_id': row['sample_id'], 'captured_at': row['captured_at'],
            'reason': row['reason'], 'burst_id': row['burst_id'], 'burst_seq': row['burst_seq'],
            'tag_text': row['tag_text'], 'mode': row['mode'], 'cue': row['cue'],
            'box': {'x': row['box_x'], 'y': row['box_y'], 'w': row['box_w'], 'h': row['box_h'],
                    'conf': row['box_conf']},
            'frame_w': row['frame_w'], 'frame_h': row['frame_h'], 'light_level': row['light_level'],
            'ir_mode': None if ir is None else bool(ir),
            'pan_deg': row['pan_deg'], 'tilt_deg': row['tilt_deg'], 'camera_id': row['camera_id'],
            'local_label': row['local_label'], 'local_conf': row['local_conf'], 'dog_id': row['dog_id'],
            'detector_model': row['detector_model'], 'pose_model': row['pose_model'],
            # Relay brief 2026-12-27: where local_label came from. 'pipeline'
            # = the label stage's own output, 'frame_guess' = this frame's
            # keypoints read by the geometric rules, null = no label.
            'label_source': row.get('label_source'),
        }

    def next_unsent(self, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Oldest sample the relay has not acknowledged and that is due."""
        now = now if now is not None else self._wall()
        rows = self._sql(f"SELECT {','.join(_COLUMNS)}, attempts, last_attempt_ts, label_source FROM {TABLE} "
                         f"WHERE sent = 0 AND rejected = 0 "
                         f"ORDER BY (reason = 'tag') DESC, captured_ts ASC, sample_id ASC LIMIT 200",
                         fetch=True)
        for r in rows:
            row = dict(zip(list(_COLUMNS) + ['attempts', 'last_attempt_ts', 'label_source'], r))
            if row['attempts'] and row['last_attempt_ts']:
                wait = ACK_RETRY_S[min(row['attempts'], len(ACK_RETRY_S)) - 1]
                if now - row['last_attempt_ts'] < wait:
                    continue
            return row
        return None

    def _may_send(self) -> bool:
        ctx = self._context(sending=True)
        return bool(ctx.get('relay_connected')) and not ctx.get('live_video') \
            and not ctx.get('stills_waiting')

    def send_next(self, send=None) -> Optional[bool]:
        """None = nothing due, True = handed to the relay, False = could not send."""
        row = self.next_unsent()
        if row is None:
            return None
        if not os.path.isfile(row['file_path']):
            self._sql(f"DELETE FROM {TABLE} WHERE sample_id = ?", (row['sample_id'],))
            self._unsent = max(0, self._unsent - 1)
            return True
        if send is None:
            from services.media.treat_evidence import send_photo_upload
            send = send_photo_upload
        ok = send(self.meta_for(row), filepath=row['file_path'], filename=f"{row['sample_id']}.jpg")
        if ok:
            self._sql(f"UPDATE {TABLE} SET attempts = attempts + 1, last_attempt_ts = ? WHERE sample_id = ?",
                      (self._wall(), row['sample_id']))
        return bool(ok)

    def on_ack(self, ack: Dict[str, Any]) -> None:
        """photo_upload_ack for a frame_sample, matched by sample_id. Without
        ok:false the sample is sent. With ok:false the relay refused these
        bytes for good: mark it rejected, keep the error, never resend."""
        if ack.get('kind') != 'frame_sample' or not ack.get('sample_id') or self._db is None:
            return
        sid = str(ack['sample_id'])
        now = self._wall()
        if ack.get('ok') is False:
            error = str(ack.get('error') or 'rejected')[:500]
            with self._db_lock:
                cur = self._db.execute(f"UPDATE {TABLE} SET rejected = 1, reject_error = ? "
                                       f"WHERE sample_id = ? AND sent = 0 AND rejected = 0", (error, sid))
                self._db.commit()
                n = cur.rowcount
            if n:
                self._unsent = max(0, self._unsent - 1)
                logger.warning(f"[FF] sample {sid} rejected by relay: {error}")
            return
        with self._db_lock:
            cur = self._db.execute(f"UPDATE {TABLE} SET sent = 1, sent_at = ? "
                                   f"WHERE sample_id = ? AND sent = 0 AND rejected = 0", (iso_z(now), sid))
            self._db.commit()
            n = cur.rowcount
        if n:
            self._roll_clock(now)
            self._sent_today += 1
            self._unsent = max(0, self._unsent - 1)

    def _sender_loop(self) -> None:
        gap = 1.0 / FF_UPLOAD_MAX_PER_S
        while self._running:
            try:
                if not self._enabled or not self._may_send():
                    self._wake_sender.wait(0.5)
                    self._wake_sender.clear()
                    continue
                t0 = time.monotonic()
                res = self.send_next()
            except Exception as e:
                logger.warning(f"[FF] send loop: {e}")
                res = False
                t0 = time.monotonic()
            if res is True:
                time.sleep(max(0.0, gap - (time.monotonic() - t0)))    # at most 2 per second
            elif res is False:
                time.sleep(5.0)
            else:
                self._wake_sender.wait(5.0)
                self._wake_sender.clear()

    # ------------------------------------------------------------- status (contract F5)

    def _peek_unsent(self) -> None:
        """Flag off: report a backlog left on disk without creating anything."""
        if self._db_path is None:
            from core.data.wimz_store import DB_PATH
            self._db_path = Path(DB_PATH)
        if not self._db_path.exists():
            return
        db = sqlite3.connect(f"file:{self._db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)).fetchone():
                cols = {r[1] for r in db.execute(f"PRAGMA table_info({TABLE})")}
                self._unsent = db.execute(f"SELECT COUNT(*) FROM {TABLE} WHERE sent = 0"
                                          + (" AND rejected = 0" if 'rejected' in cols else "")).fetchone()[0]
        finally:
            db.close()

    def status_fields(self) -> Dict[str, Any]:
        enabled = self.enabled()
        if not self._counts_loaded:
            try:
                with self._lock:
                    if enabled:
                        self._open_db()
                        self._load_counts()
                    else:
                        self._peek_unsent()
            except Exception as e:
                logger.debug(f"[FF] counts unavailable: {e}")
        if self._counts_loaded:
            self._roll_clock(self._wall())
        return {'frame_feed_enabled': enabled, 'frame_feed_saved_today': int(self._saved_today),
                'frame_feed_sent_today': int(self._sent_today), 'frame_feed_unsent': int(self._unsent)}


# ---------------------------------------------------------------- robot context

_models_cache: Optional[Tuple[str, str]] = None


def _robot_context(sending: bool = False) -> Dict[str, Any]:
    """What the worker needs from the rest of the robot. Read on the worker /
    sender thread, never on the detection loop."""
    out: Dict[str, Any] = {}
    if sending:
        try:
            from services.media.treat_evidence import relay_client
            rc = relay_client()
            out['relay_connected'] = bool(rc is not None and getattr(rc, '_connected', False))
        except Exception:
            out['relay_connected'] = False
        try:
            from services.streaming.webrtc import get_webrtc_service
            out['live_video'] = get_webrtc_service().active_session_count() > 0
        except Exception:
            out['live_video'] = False
        try:                                    # treat_evidence stills go first
            from services.media import treat_evidence
            svc = treat_evidence._service
            out['stills_waiting'] = bool(svc is not None and svc.unsent())
        except Exception:
            out['stills_waiting'] = False
        return out
    from services.media.treat_evidence import gimbal_offsets, ir_mode
    out['pan_deg'], out['tilt_deg'] = gimbal_offsets()
    out['ir_mode'] = ir_mode()
    try:
        from core.state import get_state
        st = get_state()
        selected, session = st.get_current_dog_id(), st.get_session_dog_id()
        dog = None
        try:
            from core.dog_identity import status_fields
            dog = status_fields(session, selected).get('active_dog_id')
        except Exception:
            pass
        out['dog_id'] = dog or selected or None
    except Exception:
        out['dog_id'] = None
    global _models_cache
    try:
        from services.perception.detector import AI_RESOLUTION
        out['ai_size'] = (AI_RESOLUTION[1], AI_RESOLUTION[0])
    except Exception:
        pass
    if _models_cache is None:
        try:
            from services.perception.detector import get_detector_service
            cfg = get_detector_service().ai.config or {}
            # One model file does both jobs on this robot: the boxes come from
            # the pose model (hef_path); detect_path is not loaded by the loop.
            stem = Path(str(cfg.get('hef_path') or '')).stem
            _models_cache = (stem, stem)
        except Exception:
            _models_cache = ('', '')
    out['models'] = _models_cache
    return out


def _robot_prepare_tag(seconds: float) -> Optional[str]:
    """Before a tag burst: None when frames will be processed, else the reason
    to refuse. In idle / manual the detection loop is asked to run
    detection-only inference for the burst."""
    try:
        from services.power.sleep_manager import is_asleep
        if is_asleep():
            return 'robot_asleep'
    except Exception:
        pass
    from services.perception.detector import get_detector_service
    det = get_detector_service()
    if getattr(det, '_ai_paused', False) or not getattr(det, 'camera_initialized', True):
        return 'detection_unavailable'
    det.request_inference_window(seconds)
    return None


# ---------------------------------------------------------------- module API

_instance: Optional[FrameFeed] = None
_instance_lock = threading.Lock()


def get_frame_feed() -> FrameFeed:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = FrameFeed()
        return _instance


def feed_frame(frame, mono: float, wall: float, dogs, behaviors, mode: str, inference_id=None,
               poses=None) -> None:
    """Detection-loop hook. A single attribute test while the flag is off."""
    ff = _instance
    if ff is not None and ff._enabled and ff._running:
        ff.feed(frame, mono, wall, dogs, behaviors, mode, inference_id, poses)


def request_burst(reason: str, cue: Optional[str] = None, tag_text: Optional[str] = None) -> None:
    """Trigger hook for cue / treat / bark. Never blocks, never raises."""
    ff = _instance
    if ff is not None and ff._enabled and ff._running:
        try:
            ff.request_burst(reason, cue=cue, tag_text=tag_text)
        except Exception:
            pass


def handle_ack(ack: Dict[str, Any]) -> None:
    ff = _instance
    if ff is not None:
        try:
            ff.on_ack(ack)
        except Exception as e:
            logger.debug(f"[FF] ack not applied: {e}")


def start_if_enabled() -> Optional[FrameFeed]:
    """Called once at startup. Creates the service (so status can report the
    4 fields) and starts its threads only when the flag is on."""
    ff = get_frame_feed()
    # The beam hook is set once, flag on or off: on_beam returns on its first
    # line while the flag is off, and set_frame_feed can then turn the feature
    # on without touching the dispenser.
    try:
        from services.reward.dispenser import get_dispenser_service
        get_dispenser_service()._frame_feed_listener = ff.on_beam
    except Exception as e:
        logger.debug(f"[FF] beam hook not set: {e}")
    if ff.enabled():
        ff.start()
    return ff
