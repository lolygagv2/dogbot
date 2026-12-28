#!/usr/bin/env python3
"""
services/perception/spin_clip.py - every camera frame of a Coach "spin" cue (2026-12-27).

The detection loop only looks at about 7-10 frames a second and loses a
spinning dog; the camera delivers 30. During a spin cue this saves EVERY frame
the camera delivers, full frame, from the cue until the answer window ends,
without waiting for the detector. The detector's box is written next to the
frame it was found on, when there is one.

How: Picamera2 calls `post_callback` for every completed frame in its own
thread. While a clip is open the hook copies the main-stream picture and its
timing into a queue; a writer thread turns them into JPEGs. While no clip is
open the hook returns at once. This only records; while a clip is open each
frame is also handed to the spin judge (services/ai/spin_facing.py), which
writes facing.csv and spin.json into the clip's folder.

  /data/spin_clips/<UTC day>_<HHMMSS>_spin_<attempt>_<id>/
      frames/000000.jpg ...      full frames (same rotation as the video)
      frames.csv                 one row per frame: times, exposure, box
      clip.json                  the cue, the result, measured frames per second

The last 20 clips are kept; older ones are removed when a new clip starts.

Short exposure (2026-12-27): the normal exposure is a whole frame (about
33 ms), which smears a turning dog. While a spin clip is open the camera is
set to a short fixed exposure (setting `spin_exposure_us`, default 8333 =
half a 60 Hz mains cycle, so the lights make no bands; 10000 for 50 Hz;
0 = leave the exposure alone) and the gain is raised to make up for the lost
light, up to the sensor's limit (`spin_gain_max`, default 16). The normal
automatic exposure is put back when the clip ends, and `guard()` (called from
the detection loop on every frame) puts it back as well if the clip was
abandoned, Coach left, or the first attempt did not take.
"""
import csv
import json
import logging
import queue
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger('SpinClip')

CLIP_DIR = Path('/data/spin_clips')
KEEP_CLIPS = 20
MAX_CLIP_S = 45.0            # safety stop if the cue never ends
QUEUE_FRAMES = 90            # about 3 s of frames waiting for the writer
JPEG_QUALITY = 90
MIN_DET_CONF = 0.25
TRICKS = ('spin',)

EXPOSURE_KEY = 'spin_exposure_us'
DEFAULT_EXPOSURE_US = 8333   # half a 60 Hz mains cycle
GAIN_MAX_KEY = 'spin_gain_max'
DEFAULT_GAIN_MAX = 16.0      # IMX708 analogue limit
RESTORE_CHECK_S = 1.5        # normal exposure must be seen again within this


def _setting(key: str, default: float) -> float:
    try:
        from core.store import get_store
        v = get_store().get_setting(key)
        return float(v) if v not in (None, '') else default
    except Exception:
        return default

CSV_HEADER = ['frame', 'file', 'time_utc', 'seconds_from_cue', 'seconds_from_watch_start', 'phase',
              'sensor_timestamp_ns', 'exposure_us', 'frame_duration_us', 'analogue_gain',
              'box_x', 'box_y', 'box_w', 'box_h', 'box_conf', 'dogs_in_view']


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'


def prune(root: Path = CLIP_DIR, keep: int = KEEP_CLIPS) -> List[str]:
    """Remove the oldest clip folders so that at most `keep` remain."""
    try:
        clips = sorted(p for p in root.iterdir() if p.is_dir() and (p / 'clip.json').exists())
    except FileNotFoundError:
        return []
    gone = []
    for p in clips[:max(0, len(clips) - keep)]:
        shutil.rmtree(p, ignore_errors=True)
        gone.append(p.name)
    return gone


class SpinClip:
    def __init__(self, root: Path = CLIP_DIR, keep: int = KEEP_CLIPS):
        self.root, self.keep = Path(root), keep
        self._lock = threading.Lock()
        self._clip: Optional[Dict[str, Any]] = None      # the open clip
        self._q: "queue.Queue" = queue.Queue(maxsize=QUEUE_FRAMES)
        self._writer: Optional[threading.Thread] = None
        self._hooked = None                               # camera object carrying our hook
        self.rotate_code = None                           # cv2 rotate code, same as the video
        self.frame_listener = None                        # spin facing: (array, time, sensor_ts, rotated, rotate_code)
        # exposure
        self.after_restore = None                         # detector: re-apply the saved calibration
        self._exp: Optional[Dict[str, Any]] = None        # the short exposure in force
        self._exp_lock = threading.Lock()
        self._normal: Dict[str, Any] = {}                 # last exposure / gain seen while normal
        self._normal_t = 0.0
        self._check: Optional[Dict[str, Any]] = None      # waiting to see the normal exposure again
        self.last_exposure: Dict[str, Any] = {}           # what happened last time (status / tests)

    # ---- camera side ---------------------------------------------------
    def hook_camera(self, camera) -> bool:
        """Ask the camera to hand over every frame. False = this camera
        cannot (USB camera): the detection loop's frames are used instead."""
        try:
            if camera is None or not hasattr(camera, 'post_callback') or not hasattr(camera, 'capture_request'):
                self._hooked = None
                return False
            camera.post_callback = self._on_request
            self._hooked = camera
            return True
        except Exception as e:
            logger.warning(f"[SPIN-CLIP] could not hook the camera: {e}")
            self._hooked = None
            return False

    @property
    def active(self) -> bool:
        return self._clip is not None

    def _on_request(self, request) -> None:
        """Camera thread, every frame. Must stay cheap and never raise."""
        clip = self._clip
        if clip is None:
            try:
                self._watch_exposure(request)
            except Exception:
                pass
            return
        try:
            now = time.time()
            if now - clip['t_cue'] > MAX_CLIP_S:
                return
            md = request.get_metadata() or {}
            array = request.make_array('main')
            self._push(clip, array, now, md)
            if self.frame_listener is not None and not clip.get('test'):
                self.frame_listener(array, now, md.get('SensorTimestamp'), False, self.rotate_code)
        except Exception as e:
            clip['errors'] += 1
            if clip['errors'] == 1:
                logger.warning(f"[SPIN-CLIP] frame hook failed: {e}")

    # ---- exposure ------------------------------------------------------
    def _watch_exposure(self, request) -> None:
        """Camera thread, no clip open. Twice a second remember the normal
        exposure; after a clip, check that the normal exposure came back."""
        now = time.time()
        chk = self._check
        if chk is None and (self._exp is not None or now - self._normal_t < 0.5):
            return
        md = request.get_metadata() or {}
        exp, gain = md.get('ExposureTime'), md.get('AnalogueGain')
        if not exp:
            return
        if chk is None:
            self._normal, self._normal_t = {'exposure_us': exp, 'gain': gain}, now
            return
        chk['frames'] += 1
        if exp > chk['short_us'] * 1.5 or (chk['normal_us'] and exp >= chk['normal_us'] * 0.8):
            self._check = None
            self.last_exposure.update(back_us=exp, back_gain=round(gain, 2) if gain else None,
                                      back_after_frames=chk['frames'], back_after_s=round(now - chk['t'], 2))
            logger.info(f"[SPIN-CLIP] normal exposure is back: {exp} us, gain {gain:.2f}, "
                        f"{chk['frames']} frames ({now - chk['t']:.2f} s) after the clip")
        elif now - chk['t'] > RESTORE_CHECK_S * (chk['tries'] + 1):
            chk['tries'] += 1
            if chk['tries'] > 5:
                self._check = None
                self.last_exposure['back_us'] = None
                logger.error(f"[SPIN-CLIP] exposure still {exp} us after {chk['tries']} attempts to put it back")
                return
            logger.warning(f"[SPIN-CLIP] exposure still {exp} us {now - chk['t']:.1f} s after the clip: putting it back again")
            self._send_normal()

    def _send_normal(self) -> bool:
        cam = self._hooked
        try:
            if cam is not None:
                cam.set_controls({'AeEnable': True})
            if self.after_restore is not None:
                self.after_restore()
            return True
        except Exception as e:
            logger.error(f"[SPIN-CLIP] could not put the normal exposure back: {e}")
            return False

    def _short_exposure(self, exposure_us: Optional[int] = None) -> None:
        """Just before the cue: short fixed exposure, gain raised to match."""
        cam = self._hooked
        want = int(exposure_us if exposure_us is not None else _setting(EXPOSURE_KEY, DEFAULT_EXPOSURE_US))
        if cam is None or want <= 0:
            return
        with self._exp_lock:
            if self._exp is not None:
                return
            try:
                n_exp = self._normal.get('exposure_us') or 33000
                n_gain = self._normal.get('gain') or 4.0
                if want >= n_exp:                       # already that short (bright room): nothing to do
                    self.last_exposure = {'changed': False, 'reason': f'normal exposure is already {n_exp} us'}
                    return
                limit = _setting(GAIN_MAX_KEY, DEFAULT_GAIN_MAX)
                try:
                    limit = min(limit, float(cam.camera_controls['AnalogueGain'][1]))
                except Exception:
                    pass
                needed = n_gain * n_exp / want
                gain = round(min(limit, needed), 2)
                self._check = None
                cam.set_controls({'AeEnable': False, 'ExposureTime': want, 'AnalogueGain': gain})
                self._exp = {'t': time.time(), 'short_us': want, 'gain': gain, 'normal_us': n_exp}
                self.last_exposure = {'changed': True, 'asked_us': want, 'asked_gain': gain,
                                      'gain_needed_for_same_brightness': round(needed, 2),
                                      'light_kept': round(min(1.0, gain / needed), 2),
                                      'normal_us': n_exp, 'normal_gain': round(n_gain, 2)}
                logger.info(f"[SPIN-CLIP] exposure {n_exp} -> {want} us, gain {n_gain:.2f} -> {gain} "
                            f"(same brightness would need {needed:.1f})")
            except Exception as e:
                logger.warning(f"[SPIN-CLIP] could not set the short exposure: {e}")

    def restore_exposure(self, why: str = 'clip ended') -> None:
        """Put the normal automatic exposure back. Safe to call any time."""
        with self._exp_lock:
            exp = self._exp
            if exp is None:
                return
            self._exp = None
            self._send_normal()
            self._check = {'t': time.time(), 'frames': 0, 'tries': 0,
                           'short_us': exp['short_us'], 'normal_us': exp['normal_us']}
            logger.info(f"[SPIN-CLIP] normal exposure asked for again ({why})")

    def guard(self, coach_mode: bool) -> None:
        """Detection loop, every frame, every mode. Nothing may leave the
        short exposure on: not a cancelled cue, not Coach stopping, not a clip
        that ran past its limit."""
        clip = self._clip
        if clip is not None and not clip.get('test'):
            if not coach_mode:
                self.end('coach_left')
            elif time.time() - clip['t_cue'] > MAX_CLIP_S:
                self.end('ran_too_long')
        elif clip is not None and time.time() - clip['t_cue'] > MAX_CLIP_S:
            self.end('ran_too_long')
        if self._exp is not None and self._clip is None:
            self.restore_exposure('no clip open')

    def offer_loop_frame(self, frame, frame_time: float) -> None:
        """Fallback for a camera without the hook: the detection loop's frames."""
        clip = self._clip
        if clip is None or self._hooked is not None or frame is None:
            return
        clip['source'] = 'detection_loop'
        array = frame.copy()
        self._push(clip, array, frame_time, {}, rotated=True)
        if self.frame_listener is not None and not clip.get('test'):
            self.frame_listener(array, frame_time, None, True, None)

    def _push(self, clip, array, now: float, md: Dict[str, Any], rotated: bool = False) -> None:
        item = (clip, clip['n_seen'], array, now, md, rotated)
        clip['n_seen'] += 1
        try:
            self._q.put_nowait(item)
        except queue.Full:
            clip['dropped'] += 1

    def note_boxes(self, dogs, ai_size: Tuple[int, int], sensor_ts: Optional[int], frame_time: float) -> None:
        """Detection loop: what the detector found on the frame with this
        sensor timestamp (or, without one, at this time)."""
        clip = self._clip
        if clip is None:
            return
        h_px, w_px = ai_size
        best, n = None, 0
        for d in dogs or []:
            try:
                if float(d.confidence) >= MIN_DET_CONF:
                    n += 1
                    if best is None or d.confidence > best.confidence:
                        best = d
            except Exception:
                continue
        row = {'t': frame_time, 'dogs': n}
        if best is not None:
            row.update(x=round(best.x1 / w_px, 4), y=round(best.y1 / h_px, 4),
                       w=round((best.x2 - best.x1) / w_px, 4), h=round((best.y2 - best.y1) / h_px, 4),
                       conf=round(float(best.confidence), 3))
        with self._lock:
            clip['boxes'].append((sensor_ts, row))

    # ---- Coach side ----------------------------------------------------
    def begin(self, trick: str, dog_id: Optional[str], dog_name: Optional[str], attempt: int,
              now: Optional[float] = None, test: bool = False, exposure_us: Optional[int] = None) -> Optional[str]:
        """The cue is about to be spoken."""
        if trick not in TRICKS:
            return None
        if self._clip is not None:
            self.end('superseded')
        now = now if now is not None else time.time()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            gone = prune(self.root, self.keep - 1)
            if gone:
                logger.info(f"[SPIN-CLIP] removed {len(gone)} old clip(s), keeping the last {self.keep}")
            cid = uuid.uuid4().hex[:12]
            d = self.root / f"{datetime.fromtimestamp(now, timezone.utc).strftime('%Y-%m-%d_%H%M%S')}_{trick}_{attempt}_{cid}"
            (d / 'frames').mkdir(parents=True)
        except Exception as e:
            logger.warning(f"[SPIN-CLIP] could not start a clip: {e}")
            return None
        self._clip = {'id': cid, 'dir': d, 'trick': trick, 'dog_id': dog_id, 'dog_name': dog_name,
                      'attempt': attempt, 't_cue': now, 't_watch': None, 't_end': None,
                      'n_seen': 0, 'dropped': 0, 'errors': 0, 'written': 0, 'boxes': [], 'rows': [],
                      'test': test,
                      'source': 'camera_every_frame' if self._hooked is not None else 'detection_loop'}
        self._short_exposure(exposure_us)
        self._clip['exposure_asked'] = dict(self.last_exposure)
        if self._writer is None or not self._writer.is_alive():
            self._writer = threading.Thread(target=self._write_loop, name='SpinClipWriter', daemon=True)
            self._writer.start()
        logger.info(f"[SPIN-CLIP] recording {d.name} ({self._clip['source']})")
        return cid

    def mark_watching(self, now: Optional[float] = None) -> None:
        clip = self._clip
        if clip is not None and clip['t_watch'] is None:
            clip['t_watch'] = now if now is not None else time.time()

    def end(self, result: Optional[str] = None, confidence: Optional[float] = None,
            behavior: Optional[str] = None, now: Optional[float] = None,
            judged_by: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The answer window is over: stop taking frames and finish the files
        (in the writer thread, so Coach does not wait)."""
        clip = self._clip
        if clip is None:
            return None
        self._clip = None
        self.restore_exposure(f"clip ended: {result}")
        clip['t_end'] = now if now is not None else time.time()
        clip['reported'] = {'result': result, 'confidence': confidence, 'behavior': behavior}
        clip['judged_by'] = judged_by
        self._q.put((clip, None, None, None, None, None))        # end marker, may wait for room
        return {'id': clip['id'], 'folder': str(clip['dir'])}

    # ---- writer thread -------------------------------------------------
    def _write_loop(self) -> None:
        import cv2
        while True:
            clip, idx, array, t, md, rotated = self._q.get()
            try:
                if idx is None:
                    self._finish(clip)
                    clip['finished'] = True
                    continue
                if clip.get('finished'):
                    continue                 # a frame that arrived after the end
                if not rotated and self.rotate_code is not None:
                    array = cv2.rotate(array, self.rotate_code)
                name = f"{idx:06d}.jpg"
                cv2.imwrite(str(clip['dir'] / 'frames' / name), array, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                clip['written'] += 1
                clip['size'] = [int(array.shape[1]), int(array.shape[0])]
                clip['rows'].append({'frame': idx, 'file': f"frames/{name}", 't': t,
                                     'sensor_ts': md.get('SensorTimestamp'), 'exposure_us': md.get('ExposureTime'),
                                     'frame_duration_us': md.get('FrameDuration'), 'gain': md.get('AnalogueGain')})
            except Exception as e:
                logger.warning(f"[SPIN-CLIP] writer: {e}")

    def _finish(self, clip: Dict[str, Any]) -> None:
        rows = clip['rows']
        with self._lock:
            boxes = list(clip['boxes'])
        by_ts = {ts: b for ts, b in boxes if ts is not None}
        loose = [b for ts, b in boxes if ts is None]
        # Frame times: the sensor's own clock is exact between frames; pin it
        # to the wall clock with the smallest delay seen in this clip.
        offs = [r['t'] - r['sensor_ts'] / 1e9 for r in rows if r['sensor_ts']]
        off = min(offs) if offs else None
        t_cue, t_watch, matched = clip['t_cue'], clip['t_watch'], 0
        with open(clip['dir'] / 'frames.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(CSV_HEADER)
            for r in rows:
                t = (r['sensor_ts'] / 1e9 + off) if (r['sensor_ts'] and off is not None) else r['t']
                r['t_frame'] = t
                b = by_ts.get(r['sensor_ts']) if r['sensor_ts'] else None
                if b is None and loose:
                    near = min(loose, key=lambda x: abs(x['t'] - r['t']))
                    b = near if abs(near['t'] - r['t']) < 0.005 else None
                matched += b is not None
                w.writerow([r['frame'], r['file'], _iso(t), round(t - t_cue, 4),
                            round(t - t_watch, 4) if t_watch else '',
                            'watching' if (t_watch and t >= t_watch) else 'cue_spoken',
                            r['sensor_ts'] or '', r['exposure_us'] or '', r['frame_duration_us'] or '',
                            round(r['gain'], 3) if r['gain'] else '',
                            *([b.get('x', ''), b.get('y', ''), b.get('w', ''), b.get('h', ''), b.get('conf', ''), b['dogs']]
                              if b else ['', '', '', '', '', ''])])
        ts = [r['t_frame'] for r in rows]
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        exps = [r['exposure_us'] for r in rows if r['exposure_us']]
        summary = {
            'clip_id': clip['id'], 'trick': clip['trick'], 'attempt': clip['attempt'],
            'dog_id': clip['dog_id'], 'dog_name': clip['dog_name'],
            'cue_time_utc': _iso(t_cue), 'watch_start_utc': _iso(t_watch) if t_watch else None,
            'end_time_utc': _iso(clip['t_end']), 'seconds': round(clip['t_end'] - t_cue, 2),
            'reported': clip.get('reported'), 'judged_by': clip.get('judged_by') or 'old spin rule (this clip only records)',
            'source': clip['source'], 'frame_size': clip.get('size'), 'jpeg_quality': JPEG_QUALITY,
            'frames_from_camera': clip['n_seen'], 'frames_saved': clip['written'],
            'frames_dropped': clip['dropped'], 'hook_errors': clip['errors'],
            'frames_per_second': round((len(ts) - 1) / (ts[-1] - ts[0]), 2) if len(ts) > 1 and ts[-1] > ts[0] else None,
            'longest_gap_ms': round(max(gaps) * 1000, 1) if gaps else None,
            'exposure_us': {'min': min(exps), 'median': sorted(exps)[len(exps) // 2], 'max': max(exps)} if exps else None,
            'exposure_asked': clip.get('exposure_asked'),
            'frames_before_short_exposure': next((i for i, r in enumerate(rows) if r['exposure_us'] and clip.get('exposure_asked', {}).get('asked_us')
                                                  and r['exposure_us'] <= clip['exposure_asked']['asked_us'] * 1.2), None),
            'detector_frames': len(boxes), 'detector_frames_with_dog': sum(1 for _, b in boxes if 'x' in b),
            'frames_with_detector_result': matched,
        }
        with open(clip['dir'] / 'clip.json', 'w') as f:
            json.dump(summary, f, indent=1)
        clip['rows'], clip['boxes'] = [], []
        logger.info(f"[SPIN-CLIP] {clip['dir'].name}: {summary['frames_saved']} frames in {summary['seconds']} s "
                    f"({summary['frames_per_second']} a second), dropped {summary['frames_dropped']}, "
                    f"boxes on {summary['detector_frames_with_dog']} of {summary['detector_frames']} detector frames")

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Tests: wait until the writer has finished everything queued."""
        end = time.time() + timeout
        while time.time() < end:
            if self._q.empty() and self._clip is None:
                time.sleep(0.15)
                if self._q.empty():
                    return True
            time.sleep(0.02)
        return False


_instance: Optional[SpinClip] = None


def get_spin_clip() -> SpinClip:
    global _instance
    if _instance is None:
        _instance = SpinClip()
    return _instance


def peek_spin_clip() -> Optional[SpinClip]:
    return _instance
